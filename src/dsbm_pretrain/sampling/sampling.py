"""Euler–Maruyama integration and inference checkpoint loading."""

import io
import math
from os import PathLike
from typing import Any
from zipfile import ZipFile

import torch
from torch import Tensor, nn

from dsbm_pretrain.dynamics import Variance, scaled_drift


@torch.no_grad()
def sample_sde(
    net: nn.Module,
    start: Tensor,
    variance: Variance,
    direction: str = "f",
    steps: int = 128,
    seed: int = 0,
    chunk: int = 1024,
    return_path: bool = False,
    generator: torch.Generator | None = None,
    omit_final_noise: bool = False,
    preserve_dtype: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Integrate the learned diffusion with final-step noise and raw endpoints.

    Backward integration advances in s = 1 - t and evaluates the network at
    original time t. No endpoint correction or projection is applied.
    """
    if direction not in ("f", "b") or steps < 1:
        raise ValueError("Bad direction or steps")
    start = (
        torch.as_tensor(start) if preserve_dtype else torch.as_tensor(start, dtype=torch.float32)
    )
    v = torch.as_tensor(variance, dtype=start.dtype, device=start.device)
    if not torch.isfinite(v).all() or (v <= 0).any():
        raise ValueError("Positive finite variance required")
    sigma = v.sqrt()
    if generator is None:
        generator = torch.Generator(device=start.device).manual_seed(seed)
    result = []
    trajectories = []
    dt = 1 / steps
    for batch in start.split(chunk):
        x = batch.clone()
        path = [x.clone()] if return_path else None
        for i in range(steps):
            tval = i / steps if direction == "f" else 1 - i / steps
            t = torch.full((len(x), 1), tval, dtype=x.dtype, device=x.device)
            drift = scaled_drift(net(x, t), t, v, direction)
            noise = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
            x = x + dt * drift
            if not (omit_final_noise and i == steps - 1):
                x = x + math.sqrt(dt) * sigma * noise
            if return_path:
                path.append(x.clone())
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite SDE endpoint")
        result.append(x)
        if return_path:
            trajectories.append(torch.stack(path, dim=1))
    if return_path:
        return torch.cat(result), torch.cat(trajectories)
    return torch.cat(result)


def draw(
    net: nn.Module,
    queries: Tensor,
    variance: Variance,
    draws: int = 8,
    steps: int = 256,
    seed: int = 0,
    direction: str = "f",
) -> Tensor:
    """Return raw conditional samples with shape ``(queries, draws, dimension)``."""
    queries = torch.as_tensor(queries, dtype=torch.float32)
    samples = sample_sde(
        net,
        queries.repeat_interleave(draws, 0),
        variance,
        direction=direction,
        steps=steps,
        seed=seed,
    )
    return samples.reshape(len(queries), draws, -1)


def read_checkpoint(checkpoint: str | PathLike[str]) -> dict[str, Any]:
    """Read a checkpoint or ``archive.zip::member.pt`` without extracting it."""
    path = str(checkpoint)
    if "::" in path:
        archive, member = path.split("::", 1)
        with ZipFile(archive) as zipped:
            return torch.load(
                io.BytesIO(zipped.read(member)), weights_only=True, map_location="cpu",
            )
    return torch.load(checkpoint, weights_only=True, map_location="cpu")


def load_weights(
    model: nn.Module,
    checkpoint: str | PathLike[str],
    direction: str = "f",
    use_ema: bool = True,
) -> dict[str, Any]:
    """Strictly load legacy inference or full Lightning weights on CPU.

    Returns available config/model_config metadata. Legacy inference files
    already contain EMA weights under forward/backward keys.
    """
    if direction not in ("f", "b"):
        raise ValueError(direction)
    state = read_checkpoint(checkpoint)
    model.load_state_dict(_direction_weights(state, direction, use_ema), strict=True)
    metadata = {key: state[key] for key in ("config", "model_config") if key in state}
    if "config" not in metadata and "config" in state.get("dsbm", {}):
        metadata["config"] = state["dsbm"]["config"]
    if "config" not in metadata and "config" in state.get("hyper_parameters", {}):
        metadata["config"] = state["hyper_parameters"]["config"]
    return metadata


def _direction_weights(state: dict[str, Any], direction: str, use_ema: bool) -> dict:
    if "state_dict" in state:
        prefix = f"{'ema' if use_ema else 'models'}.{direction}."
        if use_ema and not any(key.startswith(prefix) for key in state["state_dict"]):
            prefix = f"models.{direction}."
        return {
            key.removeprefix(prefix): value
            for key, value in state["state_dict"].items()
            if key.startswith(prefix)
        }
    return state["forward" if direction == "f" else "backward"]


def export_weights(checkpoint: str | PathLike[str], output: str | PathLike[str]) -> None:
    """Export selected EMA weights and experiment metadata from a full checkpoint."""
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    torch.save(
        {
            "forward": _direction_weights(state, "f", use_ema=True),
            "backward": _direction_weights(state, "b", use_ema=True),
            "cycle": state["epoch"] + 1,
            "config": state["dsbm"]["config"],
        },
        output,
    )


__all__ = ["sample_sde", "draw", "load_weights", "export_weights"]
