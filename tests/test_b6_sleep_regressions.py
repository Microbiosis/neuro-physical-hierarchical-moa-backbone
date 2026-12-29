"""B6 睡眠记忆写入、回放与统计回归。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.sleep_subconscious_neuro_operators import (  # noqa: E402
    sleep_subconscious_neuro_operators as sleep,
)


def _config() -> sleep.WakeSleepCLSConfig:
    return sleep.WakeSleepCLSConfig(
        d_in=4,
        d_out=3,
        d_neo=8,
        d_dg=8,
        d_dream_latent=4,
        n_dream_anchors=2,
        n_ca3_slots=4,
        task_mode="classification",
    )


def test_issue_074_memory_slots_preserve_samples() -> None:
    memory = sleep.HippocampalCA3Engram(d_in=4, n_slots=8)
    samples = torch.randn(5, 4)
    memory.observe_wake_batch(samples)
    torch.testing.assert_close(memory.means[:5], samples)


def test_issue_075_invalid_labels_do_not_mutate_memory() -> None:
    model = sleep.WakeSleepConsolidationOp(_config())
    x = torch.randn(5, 4)
    target = torch.tensor([0, 1, 2, 0, 99])
    before = model.ca3.counts.clone()

    with pytest.raises((IndexError, ValueError), match="label|target|class|range"):
        model.wake_step(x, target)
    torch.testing.assert_close(model.ca3.counts, before)


def test_issue_076_single_label_is_not_broadcast() -> None:
    model = sleep.WakeSleepConsolidationOp(_config())
    with pytest.raises(ValueError, match="label|target|batch|one per"):
        model.wake_step(torch.randn(5, 4), torch.tensor([1]))


def test_issue_077_empty_wake_batch_is_rejected() -> None:
    model = sleep.WakeSleepConsolidationOp(_config())
    with pytest.raises(ValueError, match="empty|batch|non-empty"):
        model.wake_step(torch.empty(0, 4), torch.empty(0, dtype=torch.long))


def test_issue_078_empty_memory_does_not_train_dream_generator() -> None:
    model = sleep.WakeSleepConsolidationOp(_config())
    before = [p.detach().clone() for p in model.dream_gen.parameters()]

    model.sleep_consolidate(
        n_nrem_steps=1,
        batch_size=4,
        enable_old_dream_replay=False,
        enable_shy_downscaling=False,
        reset_ca3_after_sleep=False,
    )
    for old, new in zip(before, model.dream_gen.parameters()):
        torch.testing.assert_close(old, new)


def test_issue_079_zero_work_sleep_does_not_increment_cycle() -> None:
    model = sleep.WakeSleepConsolidationOp(_config())
    model.sleep_consolidate(
        n_nrem_steps=0,
        enable_swr_replay=False,
        enable_old_dream_replay=False,
        enable_shy_downscaling=False,
        reset_ca3_after_sleep=False,
    )
    assert model.sleep_cycles == 0


def test_issue_080_weighted_dream_sampling_matches_probabilities() -> None:
    generator = sleep.NeocorticalDreamGenerator(
        d_in=4,
        d_latent=2,
        d_hid=4,
        n_anchors=2,
    )
    generator.anchor_mass.copy_(torch.tensor([9.0, 1.0]))
    generator.anchor_mu.zero_()
    generator.anchor_mu[:, 0] = torch.tensor([0.0, 1.0])
    generator.anchor_var.zero_()
    generator.decode = lambda z: z[:, 0]
    torch.manual_seed(0)

    draws = torch.cat([generator.sample_dreams(2) for _ in range(4000)])
    counts = torch.bincount(draws.long(), minlength=2).double() / 4000.0
    torch.testing.assert_close(
        counts,
        torch.tensor([1.8, 0.2], dtype=counts.dtype),
        rtol=0.0,
        atol=0.05,
    )


def test_issue_081_mixed_batch_size_one_stays_one(monkeypatch) -> None:
    model = sleep.WakeSleepConsolidationOp(_config())
    model.ca3.observe_wake_batch(torch.randn(2, _config().d_in))
    model.dream_gen.fit_dream_anchors(torch.randn(4, _config().d_dream_latent))
    model.sleep_cycles = 1
    seen = []
    original = sleep.NeocorticalDreamGenerator.vae_loss

    def record(self, x, *args, **kwargs):
        seen.append(x.shape[0])
        return original(self, x, *args, **kwargs)

    monkeypatch.setattr(sleep.NeocorticalDreamGenerator, "vae_loss", record)
    report = model.sleep_consolidate(
        n_nrem_steps=1,
        batch_size=1,
        enable_old_dream_replay=True,
        enable_shy_downscaling=False,
        reset_ca3_after_sleep=False,
    )
    assert seen == [1]
    assert math.isfinite(report["last_nrem_loss"])
    assert math.isfinite(report["last_rem_orth"])


def test_issue_082_zero_anchors_is_rejected() -> None:
    with pytest.raises(ValueError, match="n_anchors|anchor|positive"):
        sleep.NeocorticalDreamGenerator(
            d_in=4,
            d_latent=2,
            d_hid=4,
            n_anchors=0,
        )


def test_issue_083_zero_energy_reduction_is_zero() -> None:
    model = sleep.WakeSleepConsolidationOp(_config())
    report = model.sleep_consolidate(
        n_nrem_steps=0,
        enable_swr_replay=False,
        enable_old_dream_replay=False,
        enable_shy_downscaling=False,
        reset_ca3_after_sleep=False,
    )
    assert report["energy_reduction_ratio"] == 0.0
