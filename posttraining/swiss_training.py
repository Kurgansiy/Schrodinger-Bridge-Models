"""Cycle-boundary training and restart for the cycle-8 Swiss Roll bridge."""

import copy
import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from .core import clv_loss, ctb_loss
from .swiss import features, indices, net, simulate, step, velocity

METHODS = ("pref", "naive_am", "naive_clv", "naive_ctb", "tsbm", "draft_k", "d2e_clv", "d2e_ctb")
Reward = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class TrainConfig:
    method: str
    seed: int = 1
    steps: int = 64
    loss_steps: int | None = None
    forward_updates: int = 80
    backward_updates: int = 100
    refresh_every: int = 40
    replay_groups: int = 512
    batch_groups: int = 32
    group_size: int = 4  # used by cLV only
    replay_mix: float = 0.0  # fraction of forward groups sampled from the frozen reference
    draft_k: int = 8
    lam: float = 1.0
    lr: float = 0.002
    backward_paths: int = 2048
    backward_batch: int = 64
    corrector_paths: int = 4096
    corrector_updates: int = 300
    corrector_batch: int = 128

    def __post_init__(self):
        object.__setattr__(self, "method", self.method.lower())
        if self.method not in METHODS:
            raise ValueError(f"Unknown method {self.method!r}. Expected one of {METHODS}")
        positive = ("steps", "forward_updates", "refresh_every", "replay_groups", "batch_groups",
                    "group_size", "draft_k", "backward_paths", "backward_batch", "corrector_paths",
                    "corrector_batch")
        for name in positive:
            v = getattr(self, name)
            if type(v) is not int or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("backward_updates", "corrector_updates"):
            v = getattr(self, name)
            if type(v) is not int or v < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.loss_steps is not None and (type(self.loss_steps) is not int
                or self.loss_steps < 1 or self.steps % self.loss_steps):
            raise ValueError("loss_steps must be a positive divisor of rollout steps")
        if self.method.endswith("_clv") and self.group_size < 2:
            raise ValueError("cLV needs at least two paths per source")
        if not (0 <= self.replay_mix <= 1):
            raise ValueError("replay_mix must be in [0, 1]")
        if self.method in ("draft_k", "naive_am", "tsbm") and self.replay_mix:
            raise ValueError("Reference-policy mixture is defined for cLV/cTB objectives")
        if self.method == "draft_k" and self.draft_k > self.steps:
            raise ValueError("draft_k cannot exceed rollout steps")
        if self.method == "draft_k" and self.loss_steps not in (None, self.steps):
            raise ValueError("DRaFT-K differentiates the rollout grid")
        if not math.isfinite(self.lam) or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lam must be finite and lr must be positive and finite")


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _clock(device: torch.device) -> float:
    _synchronize(device)
    return time.perf_counter()


def _rng_state(device: torch.device) -> dict:
    state = {"cpu": torch.get_rng_state(), "device_type": device.type}
    if device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    elif device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng(state: dict, device: torch.device) -> None:
    if state["device_type"] != device.type:
        raise ValueError("Exact restart requires the device type recorded in the checkpoint")
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"].cpu())
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator"].cpu(), device)


@contextmanager
def preserve_rng(device: torch.device | str) -> Iterator[None]:
    """Isolate evaluation draws from training on the same device."""
    device = torch.device(device)
    state = _rng_state(device)
    try:
        yield
    finally:
        _restore_rng(state, device)


class SwissTrainer:
    """Trains a controller against a frozen pair of scaled DSBM drifts.

    The defaults preserve the pilot's sampling, initializer order, loss scaling and Adam
    updates. Training time includes reference-corrector initialization, forward rollout and
    fitting, and backward rollout and fitting. Checkpoint I/O and external evaluation are excluded.
    """

    def __init__(self, cfg: TrainConfig, fwd: nn.Module, bwd: nn.Module, source: Tensor,
                 reward: Reward, resume: dict | None = None):
        self.cfg, self.source, self.reward = cfg, source, reward
        self.fwd = fwd.eval().requires_grad_(False)
        self.bwd = bwd.eval().requires_grad_(False)
        self.device = source.device
        self.group = cfg.group_size if cfg.method.endswith("_clv") else 1
        self.loss_steps = cfg.loss_steps or cfg.steps
        self.cycle = 0
        self.last_metrics: dict = {}
        self.modules: dict[str, nn.Module] = {}
        self.optimizers: dict[str, torch.optim.Optimizer] = {}
        self.control: nn.Module | None = None
        begin = _clock(self.device)
        if cfg.method != "pref":
            torch.manual_seed(cfg.seed)
            # These three networks were always initialized, in this order, in the archived pilot.
            self.control = net(3, 2, self.device)
            reverse = net(3, 2, self.device)
            partition = net(2, 1, self.device)
            self.modules["control"] = self.control
            forward_params = list(self.control.parameters())
            if cfg.method.endswith("_ctb"):
                self.modules["partition"] = partition
                forward_params.extend(partition.parameters())
            self.optimizers["forward"] = torch.optim.Adam(forward_params, lr=cfg.lr)
            if cfg.method.startswith("d2e_"):
                self.modules["reverse"] = reverse
                self.optimizers["backward"] = torch.optim.Adam(reverse.parameters(), lr=cfg.lr)
            if cfg.method == "tsbm":
                old = net(2, 2, self.device)
                if resume is None and cfg.corrector_updates:
                    old_opt = torch.optim.Adam(old.parameters(), lr=cfg.lr)
                    path = simulate(self.fwd, None, self._starts(cfg.corrector_paths), cfg.steps)
                    self._fit_corrector(old, old_opt, path, cfg.corrector_updates)
                current = copy.deepcopy(old)
                self.modules.update(old_corrector=old.requires_grad_(False), corrector=current)
                self.optimizers["backward"] = torch.optim.Adam(current.parameters(), lr=cfg.lr)
        if resume is not None:
            self._restore(resume)
        else:
            self.init_seconds = _clock(self.device) - begin
            self.train_seconds = self.init_seconds
            self._rng = _rng_state(self.device)

    def _starts(self, count: int) -> Tensor:
        return self.source[indices(len(self.source), count, self.device)]

    def _loss_grid(self, path: Tensor) -> Tensor:
        stride = self.cfg.steps // self.loss_steps
        return path if stride == 1 else path[:, ::stride]

    def _scaled_reward(self, end: Tensor) -> Tensor:
        value = self.reward(end)
        if value.shape != end.shape[:-1]:
            raise ValueError(f"Reward returned {tuple(value.shape)} for points {tuple(end.shape)}")
        return value if self.cfg.lam == 1.0 else self.cfg.lam * value

    def _forward_paths(self) -> Tensor:
        cfg = self.cfg
        starts = self._starts(cfg.replay_groups).repeat_interleave(self.group, 0)
        n_ref = round(cfg.replay_mix * cfg.replay_groups) * self.group
        if n_ref == 0 or n_ref == len(starts):
            policy = self.control if n_ref == 0 else None
            return simulate(self.fwd, policy, starts, cfg.steps)
        # Random sources are exchangeable. Split at a group boundary so each conditional
        # variance uses independent trajectories from a single behavior and the same x0.
        ref = simulate(self.fwd, None, starts[:n_ref], cfg.steps)
        current = simulate(self.fwd, self.control, starts[n_ref:], cfg.steps)
        return torch.cat((ref, current))

    def _fit_corrector(self, model: nn.Module, opt: torch.optim.Optimizer,
                       path: Tensor, count: int) -> Tensor:
        for _ in range(count):
            p = path[indices(len(path), self.cfg.corrector_batch, self.device)]
            loss = (model(p[:, -1]) - (p[:, 0] - p[:, -1])).square().mean()
            step(opt, loss)
        return loss.detach()

    def _adjoint_targets(self, path: Tensor, f: Tensor) -> Tensor:
        # Batched lean-adjoint recursion on the frozen reference drift, matching the pilot.
        x = f[..., :2].detach().requires_grad_()
        drift = velocity(self.fwd, x, f[..., 2:])
        jac = torch.stack([torch.autograd.grad(drift[..., j].sum(), x, retain_graph=j == 0)[0]
                           for j in range(2)], -2)
        end = path[:, -1].detach().requires_grad_()
        grad, = torch.autograd.grad(self._scaled_reward(end).sum(), end)
        if self.cfg.method == "tsbm":
            with torch.no_grad():
                a = self.modules["corrector"](end) - self.modules["old_corrector"](end) - grad
        else:
            a = -grad
        targets = []
        for j in reversed(range(self.loss_steps)):
            a = a + (jac[:, j] * a.unsqueeze(-1)).sum(-2) / self.loss_steps
            targets.append(-a)
        return torch.stack(targets[::-1], 1)

    def _forward_cache(self) -> tuple[Tensor, Tensor, Tensor | None]:
        path = self._loss_grid(self._forward_paths())
        f, b = features(path)
        if self.cfg.method in ("tsbm", "naive_am"):
            return f, self._adjoint_targets(path, f), None
        with torch.no_grad():
            inc = path[:, 1:] - path[:, :-1]
            dt_steps = self.loss_steps
            innov = inc - velocity(self.fwd, f[..., :2], f[..., 2:]) / dt_steps
            reward = self._scaled_reward(path[:, -1])
            if "reverse" in self.modules:
                rev_innov = -inc - velocity(self.bwd, b[..., :2], b[..., 2:], True) / dt_steps
                v = self.modules["reverse"](b)
                offset = -(v * (rev_innov - .5 * v / dt_steps)).sum((1, 2)) - reward
            else:
                offset = -reward
        return f, innov, offset

    def _forward_phase(self) -> Tensor:
        cfg = self.cfg
        opt = self.optimizers["forward"]
        group_ids = torch.arange(self.group, device=self.device)
        for i in range(cfg.forward_updates):
            if cfg.method == "draft_k":
                loss = self._draft_loss()
            else:
                if i % cfg.refresh_every == 0:
                    f, target, offset = self._forward_cache()
                if cfg.refresh_every == 1 and cfg.batch_groups == cfg.replay_groups:
                    ids = torch.arange(len(f), device=self.device)
                else:
                    ids = indices(cfg.replay_groups, cfg.batch_groups, self.device)
                    ids = (ids[:, None] * self.group + group_ids).flatten()
                u = self.control(f[ids])
                if offset is None:
                    loss = (u - target[ids]).square().mean()
                else:
                    delta = (u * (target[ids] - .5 * u / self.loss_steps)).sum((1, 2)) + offset[ids]
                    if self.group > 1:
                        loss = clv_loss(delta.reshape(-1, self.group))
                    else:
                        loss = ctb_loss(delta, self.modules["partition"](f[ids, 0, :2]).flatten())
            step(opt, loss)
        return loss.detach()

    def _draft_loss(self) -> Tensor:
        """Differentiate reward through the last K transitions and charge energy on all N."""
        cfg = self.cfg
        x = self._starts(cfg.batch_groups)
        cut = cfg.steps - cfg.draft_k
        prefix = []
        energy = torch.zeros(len(x), device=self.device, dtype=x.dtype)
        for i in range(cfg.steps):
            # Store detached prefix features. Their controls still receive the direct
            # gradient of the full-horizon KL cost, even though the path state is detached.
            with torch.no_grad() if i < cut else nullcontext():
                t = torch.full_like(x[:, :1], i / cfg.steps)
                inputs = torch.cat((x, t), -1)
                u = self.control(inputs)
                if i < cut:
                    prefix.append(inputs)
                else:
                    energy = energy + u.square().sum(-1)
                drift = velocity(self.fwd, x, t) + u
                x = x + drift / cfg.steps + torch.randn_like(x) / cfg.steps**.5
        if prefix:
            prefix_control = self.control(torch.stack(prefix, 1))
            energy = energy + prefix_control.square().sum((1, 2))
        return (.5 * energy / cfg.steps - self._scaled_reward(x)).mean()

    def _backward_phase(self) -> Tensor | None:
        cfg = self.cfg
        if "backward" not in self.optimizers or cfg.backward_updates == 0:
            return None
        opt = self.optimizers["backward"]
        path = simulate(self.fwd, self.control, self._starts(cfg.backward_paths), cfg.steps)
        if cfg.method == "tsbm":
            return self._fit_corrector(self.modules["corrector"], opt, path, cfg.backward_updates)
        path = self._loss_grid(path)
        _, b = features(path)
        with torch.no_grad():
            target = ((path[:, :-1] - path[:, 1:]) * self.loss_steps
                      - velocity(self.bwd, b[..., :2], b[..., 2:], True))
        for _ in range(cfg.backward_updates):
            ids = indices(len(path), cfg.backward_batch, self.device)
            loss = (self.modules["reverse"](b[ids]) - target[ids]).square().mean()
            step(opt, loss)
        return loss.detach()

    def run_cycle(self) -> dict:
        """Advance exactly one outer cycle, returning synchronized compute and actual work."""
        _restore_rng(self._rng, self.device)
        begin = _clock(self.device)
        loss_f = self._forward_phase() if self.control is not None else None
        split = _clock(self.device)
        loss_b = self._backward_phase()
        finish = _clock(self.device)
        self._rng = _rng_state(self.device)
        self.cycle += 1
        elapsed = finish - begin
        self.train_seconds += elapsed
        cfg = self.cfg
        forward_updates = cfg.forward_updates if loss_f is not None else 0
        backward_updates = cfg.backward_updates if loss_b is not None else 0
        if cfg.method == "draft_k":
            forward_paths = forward_updates * cfg.batch_groups
        else:
            refreshes = math.ceil(forward_updates / cfg.refresh_every)
            forward_paths = refreshes * cfg.replay_groups * self.group
        init_updates = cfg.corrector_updates if cfg.method == "tsbm" else 0
        self.last_metrics = dict(
            cycle=self.cycle, forward_seconds=split - begin, backward_seconds=finish - split,
            cycle_seconds=elapsed, train_seconds=self.train_seconds, init_seconds=self.init_seconds,
            forward_updates=forward_updates, backward_updates=backward_updates,
            init_updates=init_updates, total_updates=init_updates + self.cycle * (
                forward_updates + backward_updates),
            forward_paths=forward_paths,
            backward_paths=cfg.backward_paths if backward_updates else 0,
            init_paths=cfg.corrector_paths if cfg.method == "tsbm" and cfg.corrector_updates else 0,
        )
        for name, loss in (("forward_loss", loss_f), ("backward_loss", loss_b)):
            if loss is not None:
                self.last_metrics[name] = float(loss)
                if not math.isfinite(self.last_metrics[name]):
                    raise FloatingPointError(f"Nonfinite {name} at cycle {self.cycle}")
        return self.last_metrics.copy()

    def run_until(self, seconds: float, on_cycle: Callable | None = None) -> None:
        """Stop at the first completed cycle at or beyond cumulative training seconds."""
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Expected a positive finite wall-clock budget")
        while self.control is not None and self.train_seconds < seconds:
            metrics = self.run_cycle()
            if on_cycle is not None:
                on_cycle(self, metrics)

    def state_dict(self) -> dict:
        """Serializable training state at the most recently completed cycle boundary."""
        return dict(version=1, config=asdict(self.cfg), cycle=self.cycle,
                    init_seconds=self.init_seconds, train_seconds=self.train_seconds,
                    last_metrics=self.last_metrics.copy(), rng=self._rng,
                    modules={k: v.state_dict() for k, v in self.modules.items()},
                    optimizers={k: v.state_dict() for k, v in self.optimizers.items()})

    def _restore(self, state: dict) -> None:
        if state.get("version") != 1 or state["config"] != asdict(self.cfg):
            raise ValueError("Checkpoint version or training configuration differs")
        if self.modules.keys() != state["modules"].keys():
            raise ValueError("Checkpoint modules differ from requested algorithm")
        for name, module in self.modules.items():
            module.load_state_dict(state["modules"][name])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        self.cycle = state["cycle"]
        self.train_seconds, self.init_seconds = state["train_seconds"], state["init_seconds"]
        self.last_metrics = state["last_metrics"].copy()
        self._rng = state["rng"]
        _restore_rng(self._rng, self.device)
