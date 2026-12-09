"""Hydra-selectable drift architecture, with legacy MLP configs preserved."""

from dsbm_pretrain.modules.drift import DriftNet
from dsbm_pretrain.modules.pixel_unet import PixelUNet


def build_drift(architecture="mlp", **kwargs):
    if architecture == "mlp":
        kwargs.pop("base_channels", None)
        kwargs.pop("channel_multipliers", None)
        return DriftNet(**kwargs)
    if architecture == "unet":
        kwargs.pop("width", None)  # inherited MLP default, unused by the U-Net
        return PixelUNet(**kwargs)
    raise ValueError(f"Unknown drift architecture: {architecture}")
