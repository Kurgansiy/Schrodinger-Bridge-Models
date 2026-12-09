"""Independent Gaussian-density oracles and gradient-boundary tests."""

import math

import pytest
import torch
from torch import nn
from torch.distributions import Normal

from d2e_tsbm.model import D2ETSBM
from d2e_tsbm.objectives import backward_mle, clv_loss, ctb_loss, discrepancy, path_log_ratio
from dsbm_pretrain.modules.drift import DriftNet
from tsbm.rewards import LinearReward


@pytest.mark.parametrize("backward", [False, True])
def test_path_ratio_matches_gaussian_densities_and_gradients(backward):
    torch.manual_seed(5)
    # Arbitrary stored states: no assumption about behavior drift or Brownian noise.
    path = torch.randn(5, 4, 2, dtype=torch.float64, requires_grad=True)
    times = torch.tensor([0.0, 0.1, 0.6, 1.0], dtype=torch.float64)
    variance = torch.tensor([0.3, 2.0], dtype=torch.float64)
    weight = nn.Parameter(torch.tensor([0.2, -0.4], dtype=torch.float64))
    reference_weight = nn.Parameter(torch.tensor(0.7, dtype=torch.float64))

    def base(x, t):
        return reference_weight * x + 2 * t

    def residual(x, t):
        return weight * (x + t)

    ratio = path_log_ratio(path, times, base, residual, variance, backward=backward)
    expected = []
    for i in range(3):
        x = path[:, i + int(backward)].detach()
        y = path[:, i + int(not backward)].detach()
        t = times[i + int(backward)].expand(5, 1)
        dt = times[i + 1] - times[i]
        mean = x + base(x, t).detach() * dt
        std = (variance * dt).sqrt()
        base_logp = Normal(mean, std).log_prob(y)
        fitted = Normal(mean + variance.sqrt() * residual(x, t) * dt, std).log_prob(y)
        expected.append((base_logp - fitted if backward else fitted - base_logp).sum(-1))
    oracle = torch.stack(expected).sum(0)
    torch.testing.assert_close(ratio, oracle)
    (actual_grad,) = torch.autograd.grad(ratio.sum(), weight, retain_graph=True)
    (oracle_grad,) = torch.autograd.grad(oracle.sum(), weight)
    torch.testing.assert_close(actual_grad, oracle_grad)
    ratio.sum().backward()
    assert path.grad is None and reference_weight.grad is None


def test_zero_residual_log_ratios_are_zero():
    path = torch.randn(4, 3, 2)
    times = torch.linspace(0, 1, 3)
    for backward in (False, True):
        ratio = path_log_ratio(
            path,
            times,
            lambda x, t: x + t,
            lambda x, t: torch.zeros_like(x),
            [1.0, 2.0],
            backward=backward,
        )
        torch.testing.assert_close(ratio, torch.zeros(4))


def test_clv_is_unbiased_and_source_conditional():
    values = torch.tensor([[1.0, 2.0, 3.0], [10.0, 12.0, 14.0]], requires_grad=True)
    assert clv_loss(values).item() == 2.5
    (grad,) = torch.autograd.grad(clv_loss(values), values)
    torch.testing.assert_close(grad, torch.tensor([[-0.5, 0.0, 0.5], [-1.0, 0.0, 1.0]]))
    torch.testing.assert_close(
        clv_loss(values + torch.tensor([[100.0], [-20.0]])), clv_loss(values)
    )
    assert clv_loss(torch.tensor([[1.0, 1.0], [10.0, 10.0]])).item() == 0
    with pytest.raises(ValueError):
        clv_loss(torch.zeros(3, 1))


def test_ctb_sign_source_partition_and_gradients():
    delta = torch.tensor([-2.0, 3.0], requires_grad=True)
    partition = torch.tensor([2.0, -3.0], requires_grad=True)
    assert ctb_loss(delta, partition).item() == 0
    loss = ctb_loss(delta, partition + 1)
    dg, zg = torch.autograd.grad(loss, (delta, partition))
    torch.testing.assert_close(dg, torch.ones(2))
    torch.testing.assert_close(zg, torch.ones(2))
    with pytest.raises(ValueError):
        ctb_loss(delta, partition[:, None])


def make_model(method="clv"):
    model = D2ETSBM(DriftNet(2, 8), DriftNet(2, 8), [0.25, 2.0], 2, 8, method).double()
    with torch.no_grad():
        model.controller.model.residual[-1].bias.copy_(torch.tensor([0.2, -0.3]))
        model.reversal.model.residual[-1].bias.copy_(torch.tensor([-0.4, 0.1]))
    return model


@pytest.mark.parametrize("method", ["clv", "ctb"])
def test_forward_stop_gradients(method):
    model = make_model(method)
    path = torch.randn(6, 4, 2, dtype=torch.float64, requires_grad=True)
    times = torch.tensor([0.0, 0.2, 0.8, 1.0], dtype=torch.float64)
    reward = nn.Linear(2, 1).double()
    delta = discrepancy(model, path, times, lambda x: reward(x).squeeze(-1), beta=2.0)
    loss = (
        clv_loss(delta.reshape(2, 3))
        if method == "clv"
        else ctb_loss(
            delta,
            model.log_partition(path[:, 0]),
        )
    )
    loss.backward()
    assert path.grad is None
    assert all(p.grad is None for p in reward.parameters())
    assert all(p.grad is None for p in model.reversal.parameters())
    assert all(p.grad is None for p in model.controller.model.reference.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.controller.model.residual.parameters()
    )
    if method == "ctb":
        assert any(p.grad is not None for p in model.partition.parameters())


def test_backward_mle_matches_nll_and_weighted_mse_and_freezes_forward():
    model = make_model()
    path = torch.randn(5, 4, 2, dtype=torch.float64, requires_grad=True)
    times = torch.tensor([0.0, 0.1, 0.7, 1.0], dtype=torch.float64)
    loss = backward_mle(model, path, times)
    nll, weighted = [], []
    for i in range(3):
        left, right = path[:, i].detach(), path[:, i + 1].detach()
        t = times[i + 1].expand(5, 1)
        dt = times[i + 1] - times[i]
        base = model.reversal.reference_drift(right, t).detach()
        v = model.reversal(right, t)
        nll.append(
            -Normal(right + (base + model.sigma * v) * dt, (model.variance * dt).sqrt())
            .log_prob(left)
            .sum(-1)
        )
        target = (left - right - base * dt) / (model.sigma * dt)
        constant = 0.5 * (2 * math.pi * model.variance * dt).log().sum()
        weighted.append(0.5 * dt * (target - v).square().sum(-1) + constant)
    oracle = torch.stack(nll).sum(0).mean()
    torch.testing.assert_close(loss, oracle)
    torch.testing.assert_close(loss, torch.stack(weighted).sum(0).mean())
    parameter = model.reversal.model.residual[-1].bias
    (actual_grad,) = torch.autograd.grad(loss, parameter, retain_graph=True)
    (oracle_grad,) = torch.autograd.grad(oracle, parameter)
    torch.testing.assert_close(actual_grad, oracle_grad)
    loss.backward()
    assert path.grad is None
    assert all(p.grad is None for p in model.controller.parameters())
    assert all(p.grad is None for p in model.reversal.model.reference.parameters())
    assert parameter.grad.abs().sum() > 0


def test_beta_and_terminal_reward_sign():
    model = D2ETSBM(DriftNet(2, 8), DriftNet(2, 8), 1.0, 2)
    path = torch.randn(3, 3, 2)
    times = torch.linspace(0, 1, 3)
    torch.testing.assert_close(
        discrepancy(model, path, times, LinearReward(), 2.0), -path[:, -1, 0] / 2
    )
    for beta in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            discrepancy(model, path, times, LinearReward(), beta)


def test_invalid_grid_and_variance():
    path = torch.randn(2, 3, 2)
    def base(x, t):
        return x
    for times, variance in [
        (torch.tensor([0.0, 0.5, 0.4]), 1.0),
        (torch.tensor([0.0, 0.5, 1.0]), 0.0),
        (torch.tensor([0.0, 0.5, 1.0]), [1.0, 2.0, 3.0]),
    ]:
        with pytest.raises(ValueError):
            path_log_ratio(path, times, base, base, variance)
