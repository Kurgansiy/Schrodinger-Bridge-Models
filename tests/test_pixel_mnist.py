import torch

from dsbm_pretrain.dynamics import scaled_drift
from dsbm_pretrain.modules.factory import build_drift
from dsbm_pretrain.objectives import regression_loss
from dsbm_pretrain.sampling.sampling import load_weights, sample_sde


def test_unet_shapes_scaling_and_objective():
    torch.set_num_threads(1)
    net = build_drift(architecture="unet", dimension=784)
    x, t = torch.randn(2, 784), torch.tensor([[0.2], [0.7]])
    assert net(x, t).shape == x.shape
    assert torch.count_nonzero(net(x, t)) == 0
    assert net(x[:, None], t[:, None]).shape == (2, 1, 784)
    with torch.no_grad():
        net.output[-1].bias.fill_(0.5)
    for direction in ("f", "b"):
        remaining = 1 - t if direction == "f" else t
        torch.testing.assert_close(
            scaled_drift(net(x, t), t, 4.0, direction), torch.ones_like(x) / remaining.sqrt()
        )
        loss = regression_loss(
            net,
            x,
            torch.randn_like(x),
            direction,
            torch.Generator().manual_seed(1),
            variance=1.0,
            time_min=0.001,
        )
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        assert net.output[-1].weight.grad is not None


def test_sampling_and_checkpoint(tmp_path):
    torch.set_num_threads(1)
    net = build_drift(architecture="unet", dimension=784)
    path = tmp_path / "weights.pt"
    torch.save({"forward": net.state_dict(), "backward": net.state_dict()}, path)
    for direction in ("f", "b"):
        restored = build_drift(architecture="unet", dimension=784)
        load_weights(restored, path, direction)
        x = torch.zeros(2, 784)
        end, trajectory = sample_sde(
            restored, x, 1.0, direction=direction, steps=2, return_path=True
        )
        assert trajectory.shape == (2, 3, 784)
        assert end.shape == x.shape and torch.isfinite(end).all()
        assert not trajectory.requires_grad
        torch.testing.assert_close(end, sample_sde(net, x, 1.0, direction=direction, steps=2))


def test_dataset_selection_normalization_and_reproducibility(monkeypatch):
    import struct

    import numpy as np

    from dsbm_pretrain.datasets.pixel_mnist import dataset

    pixels = np.arange(8 * 784, dtype=np.uint8).reshape(8, 784)
    labels = np.array([3, 2, 1, 3, 2, 3, 2, 0], dtype=np.uint8)
    calls = []

    def fake_read(root, name, download):
        calls.append(name)
        if "images" in name:
            return struct.pack(">IIII", 2051, 8, 28, 28) + pixels.tobytes()
        return struct.pack(">II", 2049, 8) + labels.tobytes()

    monkeypatch.setattr(dataset, "read_file", fake_read)
    a = dataset.PixelMNIST("unused", limit=2, seed=4)
    b = dataset.PixelMNIST("unused", limit=2, seed=4)
    torch.testing.assert_close(a.source, b.source)
    assert a.source.shape == (2, 784) and a.target.shape == (2, 784)
    assert a.source.min() >= -1 and a.source.max() <= 1
    full = dataset.PixelMNIST("unused", split="validation")
    torch.testing.assert_close(full.source, torch.tensor(pixels[labels == 3]).float() / 127.5 - 1)
    torch.testing.assert_close(full.target, torch.tensor(pixels[labels == 2]).float() / 127.5 - 1)
    assert any(name.startswith("t10k") for name in calls)


def test_legacy_configs_keep_mlp_weights():
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    from dsbm_pretrain.modules.drift import DriftNet

    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        for name in ("gaussians", "swiss_roll", "colored_mnist"):
            cfg = compose(config_name=f"dsbm/{name}")
            model = build_drift(**cfg.model)
            assert isinstance(model, DriftNet)
            model.load_state_dict(DriftNet(**cfg.model).state_dict(), strict=True)


def test_pixel_loss_uses_existing_mean_over_all_coordinates():
    from dsbm_pretrain.dynamics import bridge_marginal, regression_target

    torch.set_num_threads(1)
    model = build_drift(architecture="unet", dimension=784)
    x0, x1 = torch.randn(2, 784), torch.randn(2, 784)
    for direction in ("f", "b"):
        loss = regression_loss(model, x0, x1, direction, torch.Generator().manual_seed(6), 2.0)
        generator = torch.Generator().manual_seed(6)
        t = 0.001 + 0.998 * torch.rand(2, 1, generator=generator)
        noise = torch.randn(x0.shape, generator=generator)
        xt = bridge_marginal(x0, x1, t, noise, 2.0)
        target = regression_target(xt, x0, x1, t, 2.0, direction)
        torch.testing.assert_close(loss, target.square().sum() / (2 * 784))
