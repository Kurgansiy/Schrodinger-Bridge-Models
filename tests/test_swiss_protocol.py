"""Regression checks for the Swiss study design and native first transition."""

import torch

from dsbm_pretrain.sampling.sampling import sample_sde
from posttraining.swiss import velocity
from posttraining.swiss_evaluation import load_cycle8
from posttraining.swiss_sweep import ROOT, jobs


def test_primary_plan_and_ablations():
    primary = list(jobs(30, False, 10.0))
    assert len(primary) == 13 * (1 + 7 * 30)
    assert len({tuple(job.items()) for job in primary}) == len(primary)
    assert all(job["seed"] == 1 for job in primary if job["method"] == "pref")
    ablations = list(jobs(1, True, 10.0))[len(list(jobs(1, False, 10.0))) :]
    assert all(job.get("variant") for job in ablations)
    assert len({tuple(job.items()) for job in ablations}) == len(ablations)


def test_native_first_step_both_directions():
    data = load_cycle8(ROOT / "DSBM_Brownian_SwissRoll_ColorMNIST.zip", "cpu")
    x = data.starts[:32]
    for direction, drift in [("f", data.forward), ("b", data.backward)]:
        gen = torch.Generator().manual_seed(7)
        t = torch.full_like(x[:, :1], 0 if direction == "f" else 1)
        noise = torch.randn(x.shape, generator=gen)
        expected = x + velocity(drift, x, t, direction == "b") + noise
        result = sample_sde(drift, x, [1.0, 1.0], direction=direction, steps=1, seed=7)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_training_restart_and_forward_only_updates():
    import io

    from posttraining.swiss_training import METHODS, SwissTrainer, TrainConfig

    data = load_cycle8(ROOT / "DSBM_Brownian_SwissRoll_ColorMNIST.zip", "cpu")
    for method in METHODS:
        cfg = TrainConfig(
            method=method,
            steps=4,
            forward_updates=2,
            backward_updates=2,
            refresh_every=2,
            replay_groups=4,
            batch_groups=2,
            backward_paths=4,
            backward_batch=2,
            corrector_updates=2,
            corrector_paths=4,
            corrector_batch=2,
            draft_k=2,
        )

        def new(state=None, cfg=cfg):
            return SwissTrainer(
                cfg, data.forward, data.backward, data.source, lambda z: z[:, 0], resume=state
            )

        training = new()
        training.run_cycle()
        stream = io.BytesIO()
        torch.save(training.state_dict(), stream)
        stream.seek(0)
        result = training.run_cycle()
        restored = new(torch.load(stream, weights_only=True))
        restored.run_cycle()
        assert result["backward_updates"] == (2 if method in ("tsbm", "d2e_clv", "d2e_ctb") else 0)
        for key, module in training.modules.items():
            for name, value in module.state_dict().items():
                torch.testing.assert_close(
                    value, restored.modules[key].state_dict()[name], atol=0, rtol=0
                )
