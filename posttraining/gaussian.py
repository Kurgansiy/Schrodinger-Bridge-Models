"""Run one post-training method on an analytic Brownian bridge reference."""

import argparse
import copy

import torch
from torch import nn

from .core import (
    Reference,
    adjoint_loss,
    clv_loss,
    corrector_loss,
    ctb_loss,
    discrepancy,
    reversal_loss,
    rollout,
)


class Controller(nn.Linear):
    def __init__(self):
        super().__init__(2, 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, t):
        return super().forward(torch.cat((x, t), dim=-1))


def brownian_reference(steps):
    # X_t = X_0 + W_t, X_0 ~ N(0,1). Exact reverse by Gaussian conditioning.
    return Reference(
        lambda x, t: torch.zeros_like(x),
        lambda x, t: -x / (1 + t),
        1.0,
        steps,
        lambda t: ((1 - 1 / steps / (1 + t)) / steps).sqrt(),
    )


def update(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def run(method, stages, updates, seed, observe=None):
    torch.manual_seed(seed)
    ref = brownian_reference(8)
    control, reverse = Controller(), Controller()
    partition = nn.Linear(1, 1)
    old = nn.Linear(1, 1)
    # E[X0-X1 | X1] = -X1/2 under this reference.
    with torch.no_grad():
        old.weight.fill_(-0.5)
        old.bias.zero_()
    corrector = copy.deepcopy(old)
    old.requires_grad_(False)
    forward_opt = torch.optim.Adam(
        list(control.parameters()) + list(partition.parameters()), lr=0.025
    )
    backward_model = corrector if method == "tsbm" else reverse
    backward_opt = torch.optim.Adam(backward_model.parameters(), lr=0.025)

    def reward(x):
        return x[:, 0]

    batch = 128
    for stage in range(1, stages + 1):
        for _ in range(updates):
            starts = torch.randn(batch, 1)
            group = 4 if method == "clv" else 1
            path = rollout(ref, starts.repeat_interleave(group, dim=0), control)
            if method == "tsbm":
                loss = adjoint_loss(ref, path, control, old, corrector, reward, 1.0)
            else:
                delta = discrepancy(ref, path, control, reverse, reward, 1.0)
                if method == "clv":
                    loss = clv_loss(delta.reshape(batch, group))
                else:
                    loss = ctb_loss(delta, partition(starts).squeeze(-1))
            update(forward_opt, loss)
        for _ in range(updates):
            path = rollout(ref, torch.randn(batch, 1), control)
            loss = (
                corrector_loss(ref, path, corrector)
                if method == "tsbm"
                else reversal_loss(ref, path, reverse)
            )
            update(backward_opt, loss)
        if observe is not None:
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                observe(stage, ref, control)
    path = rollout(ref, torch.randn(10000, 1), control)
    x, y = path[:, 0, 0], path[:, -1, 0]
    print(
        f"{method}: terminal mean={y.mean():.3f} (target 2), "
        f"variance={y.var():.3f} (target 2), "
        f"endpoint covariance={torch.cov(torch.stack((x, y)))[0, 1]:.3f} (target 1)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["tsbm", "clv", "ctb"])
    parser.add_argument("--stages", type=int, default=6)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    run(args.method, args.stages, args.updates, args.seed)
