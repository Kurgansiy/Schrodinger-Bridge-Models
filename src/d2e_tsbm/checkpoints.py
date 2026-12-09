"""Strict legacy residual-weight import; Lightning checkpoints use native resume."""

import torch

from dsbm_pretrain.sampling.sampling import read_checkpoint


def load_legacy_residuals(model, checkpoint, *, reference_checkpoint):
    """Load mdavydov's cLV/cTB export with its matching cycle-8 base.

    This is a weight-only warm start: the archive contains no optimizer states.
    Original Swiss exports assume sigma=1 and r(x)=x, beta=1. The caller chooses
    the reward for any subsequent experiment explicitly in Hydra.
    """
    if str(checkpoint).endswith(".zip"):
        method = "cLV" if model.method == "clv" else "cTB"
        checkpoint = f"{checkpoint}::{method}.pt"
    state = read_checkpoint(checkpoint)
    reference = read_checkpoint(reference_checkpoint)
    if state.get("method", "").lower() != model.method:
        raise ValueError("Legacy checkpoint method does not match model")
    if state.get("base_cycle") is None or state["base_cycle"] != reference.get("cycle"):
        raise ValueError("Legacy checkpoint requires its original pretrained base_cycle")
    if model.variance.numel() not in (1, 2) or not torch.all(model.variance == 1):
        raise ValueError("Legacy Swiss residuals require unit diffusion")
    # Verify the supplied base was actually used to construct the model.
    for key, module in (("forward", model.controller), ("backward", model.reversal)):
        loaded = module.model.reference.state_dict()
        if set(loaded) != set(reference[key]) or any(
            not torch.equal(value.cpu(), reference[key][name]) for name, value in loaded.items()
        ):
            raise ValueError("Model reference weights differ from reference_checkpoint")
    modules = state["modules"]
    model.controller.model.residual.load_state_dict(modules["control"], strict=True)
    model.reversal.model.residual.load_state_dict(modules["reverse"], strict=True)
    if model.partition is not None:
        model.partition.load_state_dict(modules["partition"], strict=True)
    return {key: value for key, value in state.items() if key != "modules"}


def load_model(checkpoint):
    """Restore a native D2E model for inference, including its frozen references."""
    from d2e_tsbm.model import D2ETSBM
    from dsbm_pretrain.modules.drift import DriftNet

    state = read_checkpoint(checkpoint)
    metadata = state.get("d2e_tsbm", {})
    if metadata.get("format_version") != 1:
        raise ValueError("Expected a native D2E Lightning checkpoint")
    cfg = state["hyper_parameters"]["config"]
    kwargs = cfg["model"]
    model = D2ETSBM(
        DriftNet(kwargs["dimension"], kwargs["width"]),
        DriftNet(kwargs["dimension"], kwargs["width"]),
        cfg["algorithm"]["variance"],
        kwargs["dimension"],
        kwargs["residual_width"],
        cfg["algorithm"]["method"],
    )
    weights = {
        key.removeprefix("model."): value
        for key, value in state["state_dict"].items()
        if key.startswith("model.")
    }
    model.load_state_dict(weights, strict=True)
    return model.eval()
