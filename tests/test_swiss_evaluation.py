"""Independent checks of the reward targets, weighted transport, and legacy sampler."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import wasserstein_distance
from torch import nn

from posttraining.swiss import simulate
from posttraining.swiss_evaluation import (
    REWARDS,
    Evaluator,
    event_values,
    load_cycle8,
    projection_directions,
    reward_values,
    sample_endpoints,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "posttraining/results"


@pytest.mark.parametrize("reward", REWARDS)
def test_weighted_transport_and_endpoint_metrics(reward):
    rng = np.random.default_rng(16)
    bank, legacy, endpoints = (rng.normal(size=(k, 2)) for k in (21, 17, 12))
    starts = endpoints[::4]
    directions = projection_directions(7)
    evaluator = Evaluator(bank, legacy, starts, reward, 0.4, directions=directions)
    metrics = evaluator.score(starts, endpoints, np.arange(len(endpoints)))
    weights = np.exp(reward_values(bank, reward) / 0.4)
    weights /= weights.sum()
    w1, w2 = [], []
    for direction in directions:
        x = endpoints @ direction
        y = bank @ direction
        w1.append(wasserstein_distance(x, y, v_weights=weights))
        # Independent 1D coupling using every distinct breakpoint of the two CDFs.
        order = np.argsort(y)
        qx = np.arange(1, len(x) + 1) / len(x)
        qy = np.cumsum(weights[order])
        qy[-1] = 1
        breaks = np.unique(np.r_[0, qx, qy])
        p = (breaks[:-1] + breaks[1:]) / 2
        dx = np.sort(x)[np.searchsorted(qx, p)] - y[order][np.searchsorted(qy, p)]
        w2.append(np.sum(dx**2 * np.diff(breaks)))
    assert metrics["sliced_w1"] == pytest.approx(np.mean(w1), abs=1e-12)
    assert metrics["sliced_w2_squared"] == pytest.approx(np.mean(w2), abs=1e-12)
    assert metrics["reference_ess"] == pytest.approx(1 / (weights @ weights))
    assert metrics["reference_raw_hits"] == event_values(bank, reward).sum()
    assert metrics["target_hit_rate"] == pytest.approx(event_values(bank, reward) @ weights)
    assert metrics["reward_gap"] == pytest.approx(metrics["mean_reward"] - metrics["target_reward"])
    assert metrics["abs_hit_gap"] == abs(metrics["hit_gap"])
    assert metrics["abs_hit_gap_pp"] == pytest.approx(100 * abs(metrics["hit_gap"]))
    real_weights = np.exp(reward_values(starts, reward) / 0.4)
    assert metrics["real_target_hit_rate"] == pytest.approx(
        np.average(event_values(starts, reward), weights=real_weights)
    )
    assert metrics["real_reference_raw_hits"] == event_values(starts, reward).sum()
    assert metrics["transport_cost"] == pytest.approx(
        np.sum((endpoints - np.repeat(starts, 4, axis=0)) ** 2, axis=1).mean()
    )
    assert metrics["control_energy"] == 5.5
    assert metrics["endpoint_to_target"] == metrics["target_to_endpoint"] == 0
    maps = evaluator.mass_maps(endpoints, edges=np.linspace(-1, 1, 8))
    for name in ("real", "legacy_target", "generated", "target", "pretrained"):
        assert maps[name].sum() == pytest.approx(1)
    assert maps["residual"].sum() == pytest.approx(0, abs=1e-12)
    assert maps["real_tilted"].sum() == pytest.approx(1)
    if reward == "grid_lines":
        np.testing.assert_array_equal(np.diff(maps["cell_edges"]), 0.5)
        assert maps["cell_target"].sum() == pytest.approx(1)
        assert maps["cell_generated"].sum() == pytest.approx(1)
        assert maps["cell_residual"].sum() == pytest.approx(0, abs=1e-12)


def test_rewards_events_and_gradients():
    points = torch.tensor([[0.15, -0.61], [0.01, 1.65], [-0.71, 0.249]], dtype=torch.float64)
    hits = ([True, True, False], [True, False, False], [False, True, False], [False, True, False])
    for name, expected_hits in zip(REWARDS, hits, strict=True):
        np.testing.assert_array_equal(event_values(points.numpy(), name), expected_hits)
        np.testing.assert_allclose(reward_values(points, name), reward_values(points.numpy(), name))
        assert torch.autograd.gradcheck(
            lambda z, name=name: reward_values(z, name), (points.clone().requires_grad_(),)
        )


def test_archive_rollout_and_historical_oracles():
    data = load_cycle8(ROOT / "DSBM_Brownian_SwissRoll_ColorMNIST.zip", "cpu")
    assert all(
        not p.requires_grad for model in (data.forward, data.backward) for p in model.parameters()
    )
    x = data.starts[:12]
    control = nn.Linear(3, 2)
    with torch.no_grad():
        control.weight.zero_()
        control.bias.copy_(torch.tensor([2.0, -1.0]))
    torch.manual_seed(3091)
    expected = torch.cat([simulate(data.forward, control, batch, 4)[:, -1] for batch in x.split(7)])
    state = torch.get_rng_state()
    ends, energy = sample_endpoints(data.forward, control, x, steps=4, batch_size=7)
    np.testing.assert_array_equal(expected, ends)
    np.testing.assert_array_equal(energy, np.full(len(x), 2.5))
    assert torch.equal(torch.get_rng_state(), state)
    base = np.load(RESULTS / "swiss_clouds24/baseline.npy")
    evaluator = Evaluator(base, base, data.real_target, "right_shift", 1)
    assert evaluator.target_summary["legacy_target_hit_rate"] == pytest.approx(0.9058620715810738)
    with (RESULTS / "swiss_geometry100/distances.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["seed"] == "1" and r["cycle"] == "24"]
    assert len(rows) == 3
    for row in rows:
        endpoints = np.load(RESULTS / f"swiss_clouds24/{row['method']}_1_24.npy")
        metrics = evaluator.score(data.starts, endpoints, np.zeros(len(endpoints)))
        for name in ("endpoint_to_target", "target_to_endpoint"):
            assert metrics[name] == pytest.approx(float(row[name]), abs=1e-13)
