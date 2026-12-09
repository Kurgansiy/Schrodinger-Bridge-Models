"""Reference compatibility, grouping and alternating-phase regression tests."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

from d2e_tsbm.checkpoints import load_legacy_residuals
from d2e_tsbm.model import D2ETSBM
from d2e_tsbm.objectives import backward_mle, discrepancy
from d2e_tsbm.trainer import D2ETSBMTrainer
from dsbm_pretrain.dynamics import scaled_drift
from dsbm_pretrain.modules.drift import DriftNet
from dsbm_pretrain.sampling.sampling import load_weights, read_checkpoint
from tsbm.rewards import LinearReward
from tsbm.sampling import sample_paths

ROOT = Path(__file__).resolve().parents[1]
BASE8 = str(ROOT / "DSBM_Brownian_SwissRoll_ColorMNIST.zip") + (
    "::dsbm_brownian_baseline/results/swiss/cycle_8.pt"
)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(7)
    torch.set_num_threads(1)


@pytest.mark.parametrize("direction", ["f", "b"])
def test_adapter_restores_physical_drift_at_original_time(direction):
    model = D2ETSBM(DriftNet(2, 8), DriftNet(2, 8), [0.2, 3.0], 2, 8)
    module = model.controller if direction == "f" else model.reversal
    with torch.no_grad():
        module.model.reference.layers[-1].bias.fill_(0.3)
        module.model.residual[-1].bias.fill_(0.7)
    x = torch.randn(4, 2)
    t = torch.tensor([[0.1], [0.3], [0.6], [0.9]])
    physical = scaled_drift(module.model(x, t), t, model.variance, direction)
    expected = module.reference_drift(x, t) + model.sigma * module(x, t)
    torch.testing.assert_close(physical, expected)
    model.train()
    assert not module.model.reference.training
    assert all(not p.requires_grad for p in module.model.reference.parameters())


def test_shared_sampler_is_identical_at_zero_control_and_keeps_final_noise():
    model = D2ETSBM.from_pretrained(ROOT / "pretrained/swiss_roll.pt", [1.0, 1.0], 2)
    start = torch.randn(4, 2, requires_grad=True)
    paths, times = sample_paths(
        model.controller.model, start, model.variance, 4, torch.Generator().manual_seed(17)
    )
    base, _ = sample_paths(
        model.controller.model.reference,
        start,
        model.variance,
        4,
        torch.Generator().manual_seed(17),
    )
    assert not paths.requires_grad
    torch.testing.assert_close(paths, base, atol=0, rtol=0)
    torch.testing.assert_close(paths[:, 0], start)
    dt = times[-1] - times[-2]
    final_mean = paths[:, -2] + dt * model.controller.drift(
        paths[:, -2],
        times[-2].expand(4, 1),
    )
    assert not torch.equal(paths[:, -1], final_mean)


def test_pretrained_checkpoint_variance_mismatch_rejected():
    with pytest.raises(ValueError, match="variance differs"):
        D2ETSBM.from_pretrained(ROOT / "pretrained/colored_mnist.pt", 1.0, 10)


@pytest.mark.parametrize("ema", [True, False])
def test_load_lightning_and_legacy_checkpoint_formats(tmp_path, ema):
    net = DriftNet(2, 8)
    state = {f"models.f.{k}": v for k, v in net.state_dict().items()}
    if ema:
        state.update({f"ema.f.{k}": v + 1 for k, v in net.state_dict().items()})
    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": state, "dsbm": {"config": {"variance": 1.0}}}, path)
    target = DriftNet(2, 8)
    assert load_weights(target, path)["config"]["variance"] == 1.0
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, net.state_dict()[key] + int(ema))


@pytest.mark.parametrize("method", ["clv", "ctb"])
def test_archived_residuals_match_original_objectives_and_sampler(method):
    model = D2ETSBM.from_pretrained(BASE8, [1.0, 1.0], 2, method=method)
    archive = ROOT / "posttraining/results/swiss_clouds24/swiss_cycle24_seed1.zip"
    load_legacy_residuals(model, archive, reference_checkpoint=BASE8)
    spec = importlib.util.spec_from_file_location("original_core", ROOT / "posttraining/core.py")
    original = importlib.util.module_from_spec(spec)
    # dataclass consults sys.modules in some Python versions.
    import sys

    sys.modules[spec.name] = original
    spec.loader.exec_module(original)
    reference = original.Reference(
        model.controller.reference_drift, model.reversal.reference_drift, 1.0, 8
    )
    paths, times = sample_paths(
        model.controller.model, torch.randn(6, 2), 1.0, 8, torch.Generator().manual_seed(8)
    )
    expected = original.discrepancy(
        reference, paths, model.controller, model.reversal, LinearReward(), 1.0
    )
    torch.testing.assert_close(
        discrepancy(model, paths, times, LinearReward(), 1.0), expected, atol=2e-5, rtol=2e-5
    )
    torch.testing.assert_close(
        backward_mle(model, paths, times), original.reversal_loss(reference, paths, model.reversal)
    )
    # Directly reproduce swiss.simulate on CPU with identical noise, without its MPS global.
    x = paths[:, 0].clone()
    generator = torch.Generator().manual_seed(8)
    for i in range(8):
        t = torch.full_like(x[:, :1], i / 8)
        velocity = model.controller.model.reference(x, t) / (1 - t).sqrt()
        velocity += model.controller.model.residual(torch.cat((x, t), -1))
        x = x + velocity / 8 + torch.randn(x.shape, generator=generator) / 8**0.5
    torch.testing.assert_close(paths[:, -1], x, atol=2e-6, rtol=2e-6)
    if method == "ctb":
        state = read_checkpoint(str(archive) + "::cTB.pt")
        assert torch.equal(model.partition[-1].bias, state["modules"]["partition"]["4.bias"])


def test_cycle_mismatch_rejected_before_loading_residuals():
    model = D2ETSBM.from_pretrained(ROOT / "pretrained/swiss_roll.pt", [1.0, 1.0], 2)
    with pytest.raises(ValueError, match="base_cycle"):
        load_legacy_residuals(
            model,
            ROOT / "posttraining/results/swiss_clouds24/swiss_cycle24_seed1.zip",
            reference_checkpoint=ROOT / "pretrained/swiss_roll.pt",
        )


@pytest.mark.parametrize("method", ["clv", "ctb"])
def test_grouping_and_fresh_backward_phase(method):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(
            config_name="d2e_tsbm/swiss_roll",
            overrides=[
                f"algorithm.method={method}",
                "algorithm.group_size=3",
                "algorithm.sde_steps=3",
                "algorithm.batch_size=2",
                "algorithm.replay_size=4",
                "algorithm.backward_size=5",
                "algorithm.behavior=reference",
                f"data.train.path={ROOT / 'data/swiss_train.npz'}",
                f"data.validation.path={ROOT / 'data/swiss_validation.npz'}",
            ],
        )
    model = D2ETSBM(DriftNet(2, 8), DriftNet(2, 8), 1.0, 2, 8, method)
    data = SimpleNamespace(source=torch.randn(16, 2), target=torch.randn(16, 2))
    trainer = D2ETSBMTrainer(model, LinearReward(), data, data, cfg)
    trainer.on_train_epoch_start()
    trainer.forward_step(0).backward()
    groups = trainer.forward_paths
    torch.testing.assert_close(groups[:, :, 0], groups[:, :1, 0].expand(-1, 3, -1))
    assert not torch.equal(groups[:, 0, 1:], groups[:, 1, 1:])
    # Make reference and updated forward laws distinguishable.
    with torch.no_grad():
        model.controller.model.residual[-1].bias.fill_(2.0)
    calls = []
    original = trainer.sample_trajectories

    def record(count):
        result = original(count)
        calls.append(result[0].clone())
        return result

    trainer.sample_trajectories = record
    model.zero_grad(set_to_none=True)
    loss = trainer.backward_step(0)
    assert len(calls) == 1 and len(calls[0]) == 5
    assert trainer.forward_paths is None
    torch.testing.assert_close(trainer.backward_paths, calls[0])
    assert not trainer.backward_paths.requires_grad
    loss.backward()
    assert all(p.grad is None for p in model.controller.parameters())
    assert any(p.grad is not None for p in model.reversal.model.residual.parameters())
    trainer.backward_step(1)
    assert len(calls) == 1  # reuse is valid while forward parameters are fixed


@pytest.mark.parametrize("method", ["clv", "ctb"])
def test_native_checkpoint_inference_without_pretrained_assets(tmp_path, method):
    from d2e_tsbm.checkpoints import load_model

    model = D2ETSBM(DriftNet(2, 8), DriftNet(2, 8), [0.3, 2.0], 2, 8, method)
    # Nonzero references and residuals ensure restoration checks more than shapes.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.2)
    path = tmp_path / "native.ckpt"
    torch.save(
        {
            "d2e_tsbm": {"format_version": 1, "method": method},
            "hyper_parameters": {
                "config": {
                    "model": {"dimension": 2, "width": 8, "residual_width": 8},
                    "algorithm": {"method": method, "variance": [0.3, 2.0]},
                }
            },
            "state_dict": {f"model.{key}": value for key, value in model.state_dict().items()},
        },
        path,
    )
    restored = load_model(path)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
    x, t = torch.randn(4, 2), torch.full((4, 1), 0.4)
    torch.testing.assert_close(restored(x, t), model(x, t), atol=0, rtol=0)
    assert not restored.training


def test_resume_rejects_changed_objective():
    from copy import deepcopy

    from omegaconf import OmegaConf

    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(
            config_name="d2e_tsbm/swiss_roll",
            overrides=[
                f"data.train.path={ROOT / 'data/swiss_train.npz'}",
                f"data.validation.path={ROOT / 'data/swiss_validation.npz'}",
            ],
        )
    model = D2ETSBM(DriftNet(2, 8), DriftNet(2, 8), 1.0, 2, 8)
    data = SimpleNamespace(source=torch.randn(4, 2), target=torch.randn(4, 2))
    trainer = D2ETSBMTrainer(model, LinearReward(), data, data, cfg)
    saved = {
        "d2e_tsbm": {"format_version": 1, "method": "clv"},
        "hyper_parameters": {"config": OmegaConf.to_container(cfg, resolve=True)},
    }
    trainer.on_load_checkpoint(saved)
    for key, value in (("beta", 2.0), ("method", "ctb"), ("sde_steps", 32)):
        changed = deepcopy(saved)
        changed["hyper_parameters"]["config"]["algorithm"][key] = value
        with pytest.raises(ValueError, match="Resume configuration differs"):
            trainer.on_load_checkpoint(changed)
