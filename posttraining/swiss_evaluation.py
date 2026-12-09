"""Frozen cycle-8 Swiss Roll bridge, reward-tilted targets and held-out diagnostics."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn

from .swiss import ROOT, DriftNet, velocity

REWARDS = ("right_shift", "inner_endpoint", "outer_endpoint", "grid_lines")
CENTERS = {"inner_endpoint": (0.0, -0.6), "outer_endpoint": (0.0, 1.9)}
BUMP_WIDTH = 0.30


def reward_values(points: Tensor | np.ndarray, name: str) -> Tensor | np.ndarray:
    """Return the unscaled reward per endpoint; Tensor inputs preserve the gradient."""
    x, y = points[..., 0], points[..., 1]
    if name == "right_shift":
        return x
    if name in CENTERS:
        cx, cy = CENTERS[name]
        exponent = -((x - cx) ** 2 + (y - cy) ** 2) / (2 * BUMP_WIDTH**2)
        return exponent.exp() if isinstance(points, Tensor) else np.exp(exponent)
    if name == "grid_lines":
        sin = torch.sin if isinstance(points, Tensor) else np.sin
        return 1 - (sin(2 * np.pi * x) * sin(2 * np.pi * y)) ** 2
    raise ValueError(f"Unknown Swiss Roll reward {name!r}")


def event_values(points: np.ndarray, name: str) -> np.ndarray:
    if name == "right_shift":
        return points[:, 0] > 0
    if name in CENTERS:
        return np.sum((points - CENTERS[name]) ** 2, axis=1) <= BUMP_WIDTH**2
    if name == "grid_lines":
        # Reward maxima lie on vertical/horizontal lines at half-integer coordinates.
        distance = np.abs(points - np.round(2 * points) / 2)
        return distance.min(axis=1) <= 0.05
    raise ValueError(f"Unknown Swiss Roll reward {name!r}")


@dataclass
class SwissData:
    forward: DriftNet
    backward: DriftNet
    source: Tensor
    starts: Tensor
    real_target: np.ndarray


def load_cycle8(archive: str | Path, device: torch.device | str) -> SwissData:
    with ZipFile(archive) as z:
        with np.load(io.BytesIO(z.read(ROOT + "data/swiss_train.npz"))) as train:
            source = torch.as_tensor(train["source"], dtype=torch.float32, device=device)
        with np.load(io.BytesIO(z.read(ROOT + "data/swiss_test.npz"))) as test:
            starts = torch.as_tensor(test["marginal_x"], dtype=torch.float32, device=device)
            target = test["marginal_y"]
        state = torch.load(
            io.BytesIO(z.read(ROOT + "results/swiss/cycle_8.pt")),
            map_location="cpu",
            weights_only=True,
        )
    if state["cycle"] != 8 or state["config"]["variance"] != [1, 1]:
        raise ValueError("Expected the cycle-8 checkpoint with diagonal unit diffusion")
    models = []
    for key in ("forward", "backward"):
        model = DriftNet(state["config"]["width"])
        model.load_state_dict(state[key])
        models.append(model.to(device).eval().requires_grad_(False))
    return SwissData(*models, source, starts, target)


@torch.inference_mode()
def sample_endpoints(
    fwd: nn.Module,
    control: nn.Module | None,
    starts: Tensor,
    *,
    steps: int = 256,
    seed: int = 3091,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Match historical Euler operations and RNG ordering. Energy is ½∫‖u‖² dt per path."""
    if steps < 1 or batch_size < 1 or len(starts) < 1:
        raise ValueError("steps, batch_size and number of starting points must be positive")
    device = starts.device
    devices = [] if device.type == "cpu" else [device]
    endpoints, energies = [], []
    with torch.random.fork_rng(devices=devices, device_type=device.type if devices else "cuda"):
        if device.type == "cpu":
            torch.default_generator.manual_seed(seed)
        else:
            # Select the actual generator for this device, including non-default CUDA devices.
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            else:
                torch.get_device_module(device).manual_seed(seed)
        for x in starts.split(batch_size):
            energy = x.new_zeros(len(x))
            for i in range(steps):
                t = torch.full_like(x[:, :1], i / steps)
                drift = velocity(fwd, x, t)
                if control is not None:
                    residual = control(torch.cat((x, t), dim=-1))
                    drift = drift + residual
                    energy = energy + residual.square().sum(-1) / (2 * steps)
                x = x + drift / steps + torch.randn_like(x) / steps**0.5
            endpoints.append(x.cpu().numpy())
            energies.append(energy.cpu().numpy())
    ends, energy = np.concatenate(endpoints), np.concatenate(energies)
    if not (np.isfinite(ends).all() and np.isfinite(energy).all()):
        raise FloatingPointError("Nonfinite Swiss Roll rollout")
    return ends, energy


def sample_reference(
    data: SwissData, *, size: int, seed: int, steps: int = 256, batch_size: int = 512
) -> np.ndarray:
    """Independent Monte Carlo draw conditional on the empirical held-out source law."""
    if size < 1:
        raise ValueError("Reference size must be positive")
    indices = np.random.default_rng(seed).integers(len(data.starts), size=size)
    starts = data.starts[torch.as_tensor(indices, device=data.starts.device)]
    return sample_endpoints(
        data.forward, None, starts, steps=steps, seed=seed, batch_size=batch_size
    )[0]


def _points(values: Tensor | np.ndarray) -> np.ndarray:
    if isinstance(values, Tensor):
        values = values.detach().cpu().numpy()
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("Expected a nonempty array of (x, y) points")
    if not np.isfinite(points).all():
        raise ValueError("Coordinates must be finite")
    return points


def projection_directions(count: int = 128) -> np.ndarray:
    """Equally spaced unoriented unit directions; the same set for every run."""
    if count < 1:
        raise ValueError("Direction count must be positive")
    angle = np.arange(count) * np.pi / count
    return np.column_stack((np.cos(angle), np.sin(angle)))


def _tilt(points: np.ndarray, name: str, beta: float) -> tuple[np.ndarray, dict]:
    if not beta > 0:
        raise ValueError("Temperature beta must be positive")
    reward = reward_values(points, name)
    hits = event_values(points, name)
    weights = np.exp((reward - np.max(reward)) / beta)
    weights /= weights.sum()
    ess = float(1 / np.sum(weights**2))
    return weights, dict(
        target_reward=float(weights @ reward),
        target_hit_rate=float(weights @ hits),
        reference_size=len(points),
        reference_raw_hits=int(hits.sum()),
        reference_ess=ess,
        reference_ess_fraction=ess / len(points),
    )


class _ProjectedTarget:
    """Cached integrals of the discrete reference quantile for exact 1D monotone coupling."""

    def __init__(self, points: np.ndarray, weights: np.ndarray, directions: np.ndarray):
        self.directions = directions
        self.projections = []
        self.second_moment = []
        for direction in directions:
            values = points @ direction
            order = np.argsort(values)
            q = values[order]
            cdf = np.r_[0.0, np.cumsum(weights[order])]
            cdf /= cdf[-1]
            mass = np.diff(cdf)
            integral = np.r_[0.0, np.cumsum(q * mass)]
            self.projections.append((q, cdf, integral))
            self.second_moment.append(np.sum(q**2 * mass))
        self._size = 0
        self._boundaries = []

    def _prepare_bins(self, size: int) -> None:
        self._size = size
        self._p = np.arange(size + 1, dtype=float) / size
        self._boundaries = []
        for q, cdf, integral in self.projections:
            index = np.searchsorted(cdf, self._p, side="right").clip(1, len(q)) - 1
            self._boundaries.append(integral[index] + q[index] * (self._p - cdf[index]))

    def distances(self, points: np.ndarray) -> tuple[float, float]:
        size = len(points)
        if size != self._size:
            self._prepare_bins(size)
        left, right = self._p[:-1], self._p[1:]
        w1, w2 = [], []
        for k, (q, cdf, integral) in enumerate(self.projections):
            x = np.sort(points @ self.directions[k])
            g = self._boundaries[k]
            # On [(i-1)/n, i/n], Q_gen = x_i. Split |x_i-Q_ref| at F_ref(x_i).
            index = np.searchsorted(q, x, side="right")
            split = cdf[index]
            middle = np.where(
                split <= left, g[:-1], np.where(split >= right, g[1:], integral[index])
            )
            delta = 2 * np.clip(split, left, right) - left - right
            w1.append(np.sum(x * delta + g[:-1] + g[1:] - 2 * middle))
            w2.append(np.mean(x**2) + self.second_moment[k] - 2 * np.sum(x * np.diff(g)))
        return max(0.0, float(np.mean(w1))), max(0.0, float(np.mean(w2)))


class Evaluator:
    """Evaluate one objective. The bank, legacy rollouts, and real test data stay distinct."""

    def __init__(
        self,
        bank: np.ndarray,
        legacy: np.ndarray,
        real_target: np.ndarray,
        reward: str,
        beta: float,
        *,
        directions: np.ndarray | None = None,
        repeats: int = 4,
    ):
        self.bank, self.legacy, self.real_target = map(_points, (bank, legacy, real_target))
        self.reward, self.repeats = reward, repeats
        if repeats < 1:
            raise ValueError("repeats must be positive")
        self.weights, target = _tilt(self.bank, reward, beta)
        self.legacy_weights, legacy_target = _tilt(self.legacy, reward, beta)
        self.real_weights, real_target_tilt = _tilt(self.real_target, reward, beta)
        self.target_summary = {
            **target,
            **{f"legacy_{k}": v for k, v in legacy_target.items()},
            **{f"real_{k}": v for k, v in real_target_tilt.items()},
        }
        self.directions = projection_directions() if directions is None else _points(directions)
        if not np.allclose(np.linalg.norm(self.directions, axis=1), 1.0):
            raise ValueError("Projection directions must be unit vectors")
        self.projected = _ProjectedTarget(self.bank, self.weights, self.directions)
        self.tree = cKDTree(self.real_target)

    def score(
        self, starts: Tensor | np.ndarray, endpoints: np.ndarray, control_energy: np.ndarray
    ) -> dict:
        starts, endpoints = _points(starts), _points(endpoints)
        if len(starts) * self.repeats == len(endpoints):
            starts = np.repeat(starts, self.repeats, axis=0)
        if len(starts) != len(endpoints) or len(endpoints) % self.repeats:
            raise ValueError("Expected contiguous groups of repeat draws per start")
        if not np.array_equal(starts[:: self.repeats].repeat(self.repeats, axis=0), starts):
            raise ValueError("Replicated starts must form contiguous equal groups")
        control_energy = np.asarray(control_energy, dtype=float)
        if control_energy.shape != (len(endpoints),) or not np.isfinite(control_energy).all():
            raise ValueError("Expected one finite control energy for each path")
        hits = event_values(endpoints, self.reward)
        metrics = dict(
            self.target_summary,
            total=len(endpoints),
            hit_count=int(hits.sum()),
            mean_reward=float(np.mean(reward_values(endpoints, self.reward))),
            hit_rate=float(np.mean(hits)),
            control_energy=float(control_energy.mean()),
            transport_cost=float(np.sum((starts - endpoints) ** 2, axis=1).mean()),
        )
        for key in ("", "legacy_", "real_"):
            for label, field, target in (
                ("reward", "mean_reward", "target_reward"),
                ("hit", "hit_rate", "target_hit_rate"),
            ):
                gap = metrics[field] - metrics[key + target]
                metrics[key + label + "_gap"] = gap
                metrics[key + "abs_" + label + "_gap"] = abs(gap)
            metrics[key + "hit_gap_pp"] = 100 * metrics[key + "hit_gap"]
            metrics[key + "abs_hit_gap_pp"] = 100 * metrics[key + "abs_hit_gap"]
        metrics["sliced_w1"], metrics["sliced_w2_squared"] = self.projected.distances(endpoints)
        first = endpoints[:: self.repeats]
        metrics["endpoint_to_target"] = float(self.tree.query(first)[0].mean())
        metrics["target_to_endpoint"] = float(cKDTree(first).query(self.real_target)[0].mean())
        return metrics

    def mass_maps(self, endpoints: np.ndarray, *, edges: np.ndarray | None = None) -> dict:
        """Cell probabilities indexed [x, y]; boundary bins include under/overflow."""
        edges = np.linspace(-4.5, 4.5, 181) if edges is None else np.asarray(edges)
        if edges.ndim != 1 or len(edges) < 2 or not (np.diff(edges) > 0).all():
            raise ValueError("Expected increasing grid edges")

        def mass(points: np.ndarray, weights: np.ndarray | None = None, bins=edges) -> np.ndarray:
            clipped = np.clip(points, bins[0], bins[-1])
            h = np.histogram2d(*clipped.T, bins=(bins, bins), weights=weights)[0]
            return h / h.sum()

        generated = mass(_points(endpoints))
        target = mass(self.bank, self.weights)
        maps = dict(
            edges=edges,
            target=target,
            generated=generated,
            residual=generated - target,
            real=mass(self.real_target),
            real_tilted=mass(self.real_target, self.real_weights),
            legacy_target=mass(self.legacy, self.legacy_weights),
            pretrained=mass(self.bank),
        )
        if self.reward == "grid_lines":
            cell_edges = np.arange(-4.5, 5.0, 0.5)
            cell_target = mass(self.bank, self.weights, cell_edges)
            cell_generated = mass(_points(endpoints), bins=cell_edges)
            maps.update(
                cell_edges=cell_edges,
                cell_target=cell_target,
                cell_generated=cell_generated,
                cell_residual=cell_generated - cell_target,
            )
        return maps
