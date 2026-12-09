"""Low-dimensional bridges on a uniform grid. Paths are [batch, time, dim]."""
from dataclasses import dataclass
from math import sqrt

import torch


@dataclass
class Reference:
    forward_drift: object  # callable(x, t) -> drift, t has shape [..., 1]
    backward_drift: object  # drift in the direction of decreasing time
    sigma: float
    steps: int
    backward_std: object = None  # optional exact discrete kernel std(t_right)

    def __post_init__(self):
        if self.steps < 1 or self.sigma <= 0:
            raise ValueError("steps and sigma must be positive")

    def kernel(self, x, t, residual=None, backward=False):
        drift = self.backward_drift if backward else self.forward_drift
        velocity = drift(x, t)
        if residual is not None:
            velocity = velocity + self.sigma * residual(x, t)
        std = self.sigma / sqrt(self.steps)
        if backward and self.backward_std is not None:
            std = self.backward_std(t)
        return torch.distributions.Normal(x + velocity / self.steps, std)


@torch.no_grad()
def rollout(ref, x0, control=None):
    states = [x0]
    for i in range(ref.steps):
        x = states[-1]
        t = torch.full_like(x[..., :1], i / ref.steps)
        states.append(ref.kernel(x, t, control).sample())
    return torch.stack(states, dim=1)


def transitions(ref, path, backward=False):
    path = path.detach()
    left, right = path[:, :-1], path[:, 1:]
    ticks = torch.arange(ref.steps, device=path.device, dtype=path.dtype)
    times = ((ticks + int(backward)) / ref.steps).view(1, -1, 1).expand_as(left[..., :1])
    return (right, times, left) if backward else (left, times, right)


def discrepancy(ref, path, control, reversal, reward, beta):
    if beta <= 0:
        raise ValueError("beta must be positive")
    delta = -reward(path[:, -1]).detach() / beta
    if delta.shape != (len(path),):
        raise ValueError("reward must return one scalar per path")
    for backward, residual in [(False, control), (True, reversal)]:
        x, t, y = transitions(ref, path, backward)
        base = ref.kernel(x, t, backward=backward).log_prob(y).detach()
        fitted = ref.kernel(x, t, residual, backward).log_prob(y)
        ratio = (fitted - base).sum(dim=(1, 2))
        delta = delta - ratio.detach() if backward else delta + ratio
    return delta


def clv_loss(grouped_delta):
    if grouped_delta.ndim != 2 or grouped_delta.shape[1] < 2:
        raise ValueError("expected [sources, independent paths per source >= 2]")
    return grouped_delta.var(dim=1, unbiased=True).mean()


def ctb_loss(delta, log_partition):
    if delta.shape != log_partition.shape:
        raise ValueError("partition and discrepancy must have matching shapes")
    return (delta + log_partition).square().mean()


def reversal_loss(ref, path, reversal):
    x, t, y = transitions(ref, path, backward=True)
    return -ref.kernel(x, t, reversal, backward=True).log_prob(y).sum((1, 2)).mean()


def corrector_loss(ref, path, corrector):
    # Brownian reference kernel over the full unit interval.
    target = (path[:, 0] - path[:, -1]) / ref.sigma**2
    return (corrector(path[:, -1]) - target).square().flatten(1).sum(1).mean()


def adjoint_loss(ref, path, control, old_corrector, corrector, reward, beta):
    end = path[:, -1].detach().requires_grad_()
    grad, = torch.autograd.grad(reward(end).sum(), end)
    adj = (-grad / beta + corrector(end) - old_corrector(end)).detach()
    losses = []
    if hasattr(ref, "grid"):
        grid = list(ref.grid(path[:, 0], "f"))
    else:
        grid = [(torch.full_like(path[:, 0, :1], i / ref.steps), 1 / ref.steps)
                for i in range(ref.steps)]
    for i in reversed(range(ref.steps)):
        x = path[:, i].detach().requires_grad_()
        t, dt = grid[i]
        drift = ref.forward_drift(x, t) + 0 * x
        vjp, = torch.autograd.grad(drift, x, grad_outputs=adj)
        adj = (adj + vjp * dt).detach()
        losses.append(dt * (control(x.detach(), t) + ref.sigma * adj).square().flatten(1).sum(1).mean())
    return torch.stack(losses).sum()


def from_dsbm(forward_net, backward_net, sigma, steps):
    """Adapt two restored DSBM drift networks with (batch, dim) inputs."""
    def adapt(net):
        net.eval().requires_grad_(False)

        def drift(x, t):
            return net(x.reshape(-1, x.shape[-1]), t.reshape(-1, 1)).reshape_as(x)

        return drift

    return Reference(adapt(forward_net), adapt(backward_net), sigma, steps)
