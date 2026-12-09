"""Swiss Roll pilot. Run from repository root with the archive in its parent."""
import copy
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from .core import clv_loss, ctb_loss

DEVICE = torch.device("mps")
OUT = Path("posttraining/results/swiss_x")
ROOT = "dsbm_brownian_baseline/"
SEED = 71


class DriftNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("frequencies", torch.empty(4))
        self.layers = nn.Sequential(nn.Linear(11, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x, t):
        phase = t * self.frequencies
        return self.layers(torch.cat((x, t, phase.sin(), phase.cos()), -1))


def net(inputs, outputs, device=DEVICE):
    model = nn.Sequential(nn.Linear(inputs, 48), nn.SiLU(), nn.Linear(48, 48),
                          nn.SiLU(), nn.Linear(48, outputs)).to(device)
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def velocity(model, x, t, backward=False):
    return model(x, t) / (t if backward else 1 - t).sqrt()


@torch.no_grad()
def simulate(model, control, x, steps):
    path = [x]
    for i in range(steps):
        t = torch.full_like(x[:, :1], i / steps)
        drift = velocity(model, x, t)
        if control is not None:
            drift += control(torch.cat((x, t), -1))
        x = x + drift / steps + torch.randn_like(x) / steps**0.5
        path.append(x)
    return torch.stack(path, 1)


def features(path):
    steps = path.shape[1] - 1
    t = torch.arange(steps, device=path.device).view(1, -1, 1).expand_as(path[:, :-1, :1]) / steps
    return (torch.cat((path[:, :-1], t), -1), torch.cat((path[:, 1:], t + 1 / steps), -1))


def step(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()


def indices(n, batch, device=None):
    return torch.randint(n, (batch,), device=DEVICE if device is None else device)


def fit_corrector(model, opt, path, count):
    for _ in range(count):
        p = path[indices(len(path), 128)]
        step(opt, (model(p[:, -1]) - (p[:, 0] - p[:, -1])).square().mean())


def adjoint_targets(fwd, path, old, current):
    f, _ = features(path)
    x = f[..., :2].detach().requires_grad_()
    drift = velocity(fwd, x, f[..., 2:])
    jac = torch.stack([torch.autograd.grad(drift[..., j].sum(), x, retain_graph=j == 0)[0]
                       for j in range(2)], -2)
    a = (current(path[:, -1]) - old(path[:, -1])).detach()
    a[:, 0] -= 1
    targets = []
    for j in reversed(range(f.shape[1])):
        a = a + (jac[:, j] * a.unsqueeze(-1)).sum(-2) / f.shape[1]
        targets.append(-a)
    return torch.stack(targets[::-1], 1)


def train(method, fwd, bwd, source, on_cycle=None, *, seed=SEED, cycles=6, export=None):
    torch.manual_seed(seed)
    control, reverse, partition = net(3, 2), net(3, 2), net(2, 1)
    opt = torch.optim.Adam([*control.parameters(), *partition.parameters()], lr=.002)
    opt_b = torch.optim.Adam(reverse.parameters(), lr=.002)
    steps, group = 64, 4 if method == "cLV" else 1
    if method == "TSBM":
        old = net(2, 2)
        fit_corrector(old, torch.optim.Adam(old.parameters(), lr=.002),
                      simulate(fwd, None, source[indices(len(source), 4096)], steps), 300)
        current = copy.deepcopy(old)
        opt_b = torch.optim.Adam(current.parameters(), lr=.002)
    for stage in range(cycles):
        for refresh in range(2):
            starts = source[indices(len(source), 512)].repeat_interleave(group, 0)
            path = simulate(fwd, control, starts, steps)
            f, b = features(path)
            if method == "TSBM":
                target = adjoint_targets(fwd, path, old, current)
            else:
                inc = path[:, 1:] - path[:, :-1]
                with torch.no_grad():
                    innovation = inc - velocity(fwd, f[..., :2], f[..., 2:]) / steps
                    rev_innov = -inc - velocity(bwd, b[..., :2], b[..., 2:], True) / steps
                    v = reverse(b)
                    offset = -(v * (rev_innov - .5 * v / steps)).sum((1, 2)) - path[:, -1, 0]
            for _ in range(40):
                ids = indices(len(path) // group, 32)
                ids = (ids[:, None] * group + torch.arange(group, device=DEVICE)).flatten()
                u = control(f[ids])
                if method == "TSBM":
                    loss = (u - target[ids]).square().mean()
                else:
                    delta = (u * (innovation[ids] - .5 * u / steps)).sum((1, 2)) + offset[ids]
                    loss = (clv_loss(delta.reshape(-1, group)) if method == "cLV" else
                            ctb_loss(delta, partition(starts[ids]).flatten()))
                step(opt, loss)
        path = simulate(fwd, control, source[indices(len(source), 2048)], steps)
        if method == "TSBM":
            fit_corrector(current, opt_b, path, 100)
        else:
            _, b = features(path)
            target = ((path[:, :-1] - path[:, 1:]) * steps
                      - velocity(bwd, b[..., :2], b[..., 2:], True))
            for _ in range(100):
                ids = indices(len(path), 64)
                step(opt_b, (reverse(b[ids]) - target[ids]).square().mean())
        if on_cycle is not None:
            on_cycle(stage + 1, control)
        print(method, stage + 1, flush=True)
    if export is not None:
        modules = {"control": control}
        if method == "TSBM":
            modules.update(old_corrector=old, corrector=current)
        else:
            modules["reverse"] = reverse
            if method == "cTB":
                modules["partition"] = partition
        export({name: {k: v.detach().cpu() for k, v in mod.state_dict().items()}
                for name, mod in modules.items()})
    return control


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS required")
    OUT.mkdir(parents=True, exist_ok=True)
    with ZipFile("DSBM_Brownian_SwissRoll_ColorMNIST.zip") as z:
        def data(split):
            return np.load(io.BytesIO(z.read(ROOT + f"data/swiss_{split}.npz")))
        train_data, test = data("train"), data("test")
        state = torch.load(io.BytesIO(z.read(ROOT + "results/swiss/selected.pt")),
                           map_location="cpu", weights_only=True)
    assert state["config"]["variance"] == [1, 1]
    models = []
    for key in ["forward", "backward"]:
        model = DriftNet(state["config"]["width"])
        model.load_state_dict(state[key])
        models.append(model.to(DEVICE).eval().requires_grad_(False))
    fwd, bwd = models
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
    source = tensor(train_data["source"])
    starts = tensor(test["marginal_x"]).repeat_interleave(4, 0)
    outputs = {"target": train_data["target"], "starts": starts.cpu().numpy()}
    metrics = {}
    for method in ["Baseline", "TSBM", "cLV", "cTB"]:
        control = None if method == "Baseline" else train(method, fwd, bwd, source)
        if control is not None:
            torch.save(control.cpu().state_dict(), OUT / (method + ".pt"))
            control.to(DEVICE)
        torch.manual_seed(3091)
        ends = torch.cat([simulate(fwd, control, part, 256)[:, -1] for part in starts.split(512)])
        assert torch.isfinite(ends).all()
        outputs[method] = ends.cpu().numpy()
        metrics[method] = float((ends[:, 0] > 0).float().mean())
        np.savez_compressed(OUT / "endpoints.npz", **outputs)
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(method, metrics[method], flush=True)


if __name__ == "__main__":
    main()
