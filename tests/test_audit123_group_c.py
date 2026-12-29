"""Regression tests for static audit Group C (#40-#49, #110-#112)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.corticospinal_chaotic_operators import (  # noqa: E402
    corticospinal_chaotic_operators as spinal,
)
from hybrid_moa_vl_operator_suite.sleep_subconscious_neuro_operators import (  # noqa: E402
    sleep_subconscious_neuro_operators as sleep,
)


def _cls_config(**overrides) -> sleep.WakeSleepCLSConfig:
    kwargs = dict(
        d_in=4,
        d_out=3,
        d_neo=8,
        d_dg=8,
        d_dream_latent=4,
        n_dream_anchors=2,
        n_ca3_slots=4,
        task_mode="classification",
    )
    kwargs.update(overrides)
    return sleep.WakeSleepCLSConfig(**kwargs)


def _reg_config(**overrides) -> sleep.WakeSleepCLSConfig:
    kwargs = dict(
        d_in=4,
        d_out=2,
        d_neo=8,
        d_dg=8,
        d_dream_latent=4,
        n_dream_anchors=2,
        n_ca3_slots=4,
        task_mode="regression",
    )
    kwargs.update(overrides)
    return sleep.WakeSleepCLSConfig(**kwargs)


def _populate_old_and_new(model: sleep.WakeSleepConsolidationOp) -> None:
    model.ca3.observe_wake_batch(torch.randn(3, model.d_in))
    model.dream_gen.fit_dream_anchors(torch.randn(4, model.dream_gen.d_latent))
    model.sleep_cycles = 1


# ---------------------------------------------------------------------------
# #40: mixed replay with batch_size=1 must not produce NaN from empty slices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_nrem_steps", [1, 3])
def test_issue_40_mixed_replay_batch_size_one_is_finite(n_nrem_steps: int) -> None:
    torch.manual_seed(40)
    model = sleep.WakeSleepConsolidationOp(_cls_config(beta_rem_orth=0.15))
    _populate_old_and_new(model)

    report = model.sleep_consolidate(
        n_nrem_steps=n_nrem_steps,
        batch_size=1,
        enable_swr_replay=True,
        enable_old_dream_replay=True,
        enable_rem_orth=True,
        enable_shy_downscaling=False,
        reset_ca3_after_sleep=False,
    )
    assert math.isfinite(report["last_nrem_loss"])
    assert math.isfinite(report["last_rem_orth"])
    for p in model.parameters():
        assert torch.isfinite(p).all()


# ---------------------------------------------------------------------------
# #41: CA3 preserves contract 074 in memory, excludes buffers from state_dict
# ---------------------------------------------------------------------------
def test_issue_41_ca3_non_persistent_by_default_and_contract_074_intact() -> None:
    torch.manual_seed(41)
    samples = torch.randn(5, 4)
    memory = sleep.HippocampalCA3Engram(d_in=4, n_slots=8)
    memory.observe_wake_batch(samples)

    # Contract 074: singleton slots preserve raw samples in-memory (exact error 0).
    torch.testing.assert_close(memory.means[:5], samples, rtol=0.0, atol=0.0)
    # Default state_dict must not export transient raw wake inputs.
    assert memory.state_dict() == {}

    model = sleep.WakeSleepConsolidationOp(_cls_config())
    model.ca3.observe_wake_batch(samples[:2])
    assert not any(k.startswith("ca3.") for k in model.state_dict().keys())

    # Opt-in persistence still works when explicitly requested.
    persistent = sleep.HippocampalCA3Engram(d_in=4, n_slots=8, persist_buffers=True)
    persistent.observe_wake_batch(samples)
    state = persistent.state_dict()
    assert set(state.keys()) == {"means", "m2", "counts"}
    torch.testing.assert_close(state["means"][:5], samples, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# #42: wake_learn_episode validates all inputs before mutating state
# ---------------------------------------------------------------------------
def test_issue_42_wake_learn_episode_rejects_bad_labels_before_mutation() -> None:
    torch.manual_seed(42)
    model = sleep.WakeSleepConsolidationOp(_cls_config())
    x = torch.randn(6, 4)
    good_y = torch.tensor([0, 1, 2, 0, 1, 2])

    bad_cases = [
        good_y[:4],                                  # missing labels
        torch.tensor([0, 1, 2, 0, 1, 2, 1]),         # extra label
        torch.tensor([0, 1, 2, 0, 1, 99]),           # invalid label in last sample
    ]
    for bad_y in bad_cases:
        counts_before = model.ca3.counts.clone()
        m_before = model.M_fast.clone()
        b_before = model.b_fast.clone()
        p_before = model.sleep_pressure.clone()

        with pytest.raises(ValueError):
            model.wake_learn_episode(x, bad_y, n_epochs=2, batch_size=2)

        torch.testing.assert_close(model.ca3.counts, counts_before)
        torch.testing.assert_close(model.M_fast, m_before)
        torch.testing.assert_close(model.b_fast, b_before)
        torch.testing.assert_close(model.sleep_pressure, p_before)

    # Empty batch rejected even with n_epochs=0.
    with pytest.raises(ValueError, match="empty|non-empty|batch"):
        model.wake_learn_episode(
            torch.empty(0, 4), torch.empty(0, dtype=torch.long), n_epochs=0
        )

    # Invalid regression target length rejected before CA3 mutation.
    reg_model = sleep.WakeSleepConsolidationOp(_reg_config())
    reg_counts_before = reg_model.ca3.counts.clone()
    with pytest.raises(ValueError):
        reg_model.wake_learn_episode(x, torch.randn(5, 2), n_epochs=1, batch_size=2)
    torch.testing.assert_close(reg_model.ca3.counts, reg_counts_before)


# ---------------------------------------------------------------------------
# #43: classification labels checked for dtype/integrality before int cast
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_target",
    [
        torch.tensor([-0.5, 1.0]),
        torch.tensor([0.0, 1.25]),
        torch.tensor([float("nan"), 1.0]),
        torch.tensor([float("inf"), 1.0]),
        torch.tensor([1e30, 0.0]),
        torch.tensor([True, False]),
        torch.tensor([0.0 + 0.0j, 1.0 + 0.0j]),
    ],
)
def test_issue_43_non_integer_classification_labels_rejected(bad_target: torch.Tensor) -> None:
    torch.manual_seed(43)
    model = sleep.WakeSleepConsolidationOp(_cls_config())
    x = torch.randn(2, 4)
    counts_before = model.ca3.counts.clone()
    m_before = model.M_fast.clone()

    with pytest.raises(ValueError, match="label|integer|finite"):
        model.wake_step(x, bad_target)

    torch.testing.assert_close(model.ca3.counts, counts_before)
    torch.testing.assert_close(model.M_fast, m_before)


def test_issue_43_exact_integral_float_and_int_labels_accepted() -> None:
    torch.manual_seed(43)
    model = sleep.WakeSleepConsolidationOp(_cls_config())
    x = torch.randn(3, 4)
    model.wake_step(x, torch.tensor([0.0, 1.0, 2.0]))
    model.wake_step(x, torch.tensor([0, 1, 2], dtype=torch.int32))
    assert float(model.ca3.counts.sum().item()) == 6.0


# ---------------------------------------------------------------------------
# #44: regression targets reject NaN, Inf, and dtype-overflow values
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_target",
    [
        torch.tensor([[float("nan"), 0.0], [0.0, 1.0]]),
        torch.tensor([[float("inf"), 0.0], [0.0, 1.0]]),
        torch.tensor([[float("-inf"), 0.0], [0.0, 1.0]]),
        torch.tensor([[1e100, 0.0], [0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[True, False], [False, True]]),
        torch.tensor([[0.0 + 0.0j, 1.0 + 0.0j], [0.0 + 0.0j, 0.0 + 0.0j]]),
    ],
)
def test_issue_44_non_finite_regression_targets_rejected(bad_target: torch.Tensor) -> None:
    torch.manual_seed(44)
    model = sleep.WakeSleepConsolidationOp(_reg_config())
    x = torch.randn(2, 4, dtype=torch.float32)
    counts_before = model.ca3.counts.clone()
    m_before = model.M_fast.clone()
    b_before = model.b_fast.clone()

    with pytest.raises(ValueError):
        model.wake_step(x, bad_target)

    torch.testing.assert_close(model.ca3.counts, counts_before)
    torch.testing.assert_close(model.M_fast, m_before)
    torch.testing.assert_close(model.b_fast, b_before)
    assert torch.isfinite(model.M_fast).all()
    assert torch.isfinite(model.b_fast).all()


# ---------------------------------------------------------------------------
# #45: zero/negative CA3 slot count rejected cleanly
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_slots", [0, -1])
def test_issue_45_non_positive_ca3_slots_rejected(bad_slots: int) -> None:
    with pytest.raises(ValueError, match="n_slots|positive"):
        sleep.HippocampalCA3Engram(d_in=4, n_slots=bad_slots)

    with pytest.raises(ValueError, match="n_slots|positive"):
        sleep.WakeSleepConsolidationOp(_cls_config(n_ca3_slots=bad_slots))


# ---------------------------------------------------------------------------
# #46: fp16 CA3 parallel Chan merge avoids c_old * c_add overflow at 256*256
# ---------------------------------------------------------------------------
def test_issue_46_fp16_ca3_merge_256_by_256_no_overflow() -> None:
    torch.manual_seed(46)
    x1 = torch.randn(256, 4) * 0.5 + 1.0
    x2 = torch.randn(256, 4) * 0.5 - 1.0
    x_all = torch.cat([x1, x2], dim=0).to(torch.float64)
    ref_mean = x_all.mean(dim=0)
    ref_m2 = ((x_all - ref_mean) ** 2).sum(dim=0)

    mem = sleep.HippocampalCA3Engram(d_in=4, n_slots=1).half()
    mem.observe_wake_batch(x1.half())
    mem.observe_wake_batch(x2.half())

    assert float(mem.counts[0].item()) == 512.0
    assert torch.isfinite(mem.means).all()
    assert torch.isfinite(mem.m2).all()
    torch.testing.assert_close(mem.means[0].float(), ref_mean.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(mem.m2[0].float(), ref_m2.float(), rtol=3e-2, atol=5e-2)


# ---------------------------------------------------------------------------
# #47: eps_glymph=0 (and fp32 underflow) must not produce NaN at zero weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_issue_47_shy_glymphatic_zero_eps_no_nan(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    model = sleep.WakeSleepConsolidationOp(_cls_config(eps_glymph=0.0)).to(device)
    with torch.no_grad():
        model.M_fast.zero_()
        model.M_fast[0, 0] = 2.0
        model.b_fast.fill_(1.0)
        model.sleep_pressure.fill_(1.0)

    pre_e, post_e, _ = model._apply_shy_glymphatic_downscaling(
        g_sleep=0.8, lambda_shy=0.5, eps_glymph=0.0, eta_shy_reset=0.5
    )
    assert math.isfinite(pre_e)
    assert math.isfinite(post_e)
    assert torch.isfinite(model.M_fast).all()
    assert float(model.M_fast[1, 1].item()) == 0.0
    assert float(model.M_fast[0, 0].item()) > 0.0

    # Tiny positive eps that underflows to 0.0 in float32 must also stay finite.
    pre_u, post_u, _ = model._apply_shy_glymphatic_downscaling(
        g_sleep=0.8, lambda_shy=0.5, eps_glymph=1e-45, eta_shy_reset=0.5
    )
    assert math.isfinite(pre_u)
    assert math.isfinite(post_u)
    assert torch.isfinite(model.M_fast).all()

    with pytest.raises(ValueError, match="eps_glymph"):
        model._apply_shy_glymphatic_downscaling(
            g_sleep=0.5, lambda_shy=0.5, eps_glymph=-0.1, eta_shy_reset=0.5
        )
    with pytest.raises(ValueError, match="eps_glymph"):
        model._apply_shy_glymphatic_downscaling(
            g_sleep=0.5, lambda_shy=0.5, eps_glymph=float("nan"), eta_shy_reset=0.5
        )


# ---------------------------------------------------------------------------
# #48: zero-step sleep with clearance disabled does not refit dream anchors
# ---------------------------------------------------------------------------
def test_issue_48_zero_step_sleep_does_not_refit_dream_anchors() -> None:
    torch.manual_seed(48)
    model = sleep.WakeSleepConsolidationOp(_cls_config())
    _populate_old_and_new(model)

    mu_before = model.dream_gen.anchor_mu.clone()
    var_before = model.dream_gen.anchor_var.clone()
    mass_before = model.dream_gen.anchor_mass.clone()
    cycles_before = model.sleep_cycles

    model.sleep_consolidate(
        n_nrem_steps=0,
        enable_swr_replay=True,
        enable_old_dream_replay=True,
        enable_shy_downscaling=False,
        reset_ca3_after_sleep=False,
    )
    torch.testing.assert_close(model.dream_gen.anchor_mu, mu_before)
    torch.testing.assert_close(model.dream_gen.anchor_var, var_before)
    torch.testing.assert_close(model.dream_gen.anchor_mass, mass_before)
    assert model.sleep_cycles == cycles_before

    with pytest.raises(ValueError, match="n_nrem_steps"):
        model.sleep_consolidate(n_nrem_steps=-1)


# ---------------------------------------------------------------------------
# #49: empty-memory clearance does not increment sleep_cycles or replay noise
# ---------------------------------------------------------------------------
def test_issue_49_empty_memory_clearance_does_not_increment_cycles_or_dream(monkeypatch) -> None:
    torch.manual_seed(49)
    model = sleep.WakeSleepConsolidationOp(_cls_config())
    called = False

    def fail_sample(self, n: int):
        nonlocal called
        called = True
        raise AssertionError("sample_dreams must not run without learned dream anchors")

    monkeypatch.setattr(sleep.NeocorticalDreamGenerator, "sample_dreams", fail_sample)

    model.sleep_consolidate(
        n_nrem_steps=5,
        enable_swr_replay=True,
        enable_old_dream_replay=True,
        enable_shy_downscaling=True,
        reset_ca3_after_sleep=True,
    )
    assert model.sleep_cycles == 0
    assert not called

    model.sleep_consolidate(
        n_nrem_steps=5,
        enable_swr_replay=True,
        enable_old_dream_replay=True,
        enable_shy_downscaling=True,
        reset_ca3_after_sleep=True,
    )
    assert model.sleep_cycles == 0
    assert not called

    # Defense in depth: even with sleep_cycles manually set, zero anchor_mass blocks replay.
    model.sleep_cycles = 1
    model.sleep_consolidate(
        n_nrem_steps=2,
        enable_swr_replay=False,
        enable_old_dream_replay=True,
        enable_shy_downscaling=False,
        reset_ca3_after_sleep=False,
    )
    assert not called
    assert model.sleep_cycles == 1


# ---------------------------------------------------------------------------
# #110 & #111: benchmark label matches Adam, forgetting tracks historical peak
# ---------------------------------------------------------------------------
def test_issue_110_benchmark_labels_adam_optimizer(capsys) -> None:
    tasks, d_in, n_classes = sleep.make_split_nonlinear_cil_tasks(
        num_tasks=2, classes_per_task=2, d_in=8, n_train_per_class=8, n_test_per_class=4, seed=110
    )
    summary = sleep.run_wake_sleep_continual_learning_benchmark(
        tasks=tasks, d_in=d_in, n_classes=n_classes,
        device=torch.device("cpu"), n_nrem_steps=1, seed=110, verbose=True,
    )
    out = capsys.readouterr().out
    assert "Wake-Only Slow Adam" in out
    assert "Slow SGD" not in out
    assert "wake_only_sgd" in summary


def test_issue_111_forgetting_uses_historical_peak(monkeypatch) -> None:
    # 3 tasks with 4 test samples each; monkeypatch forward to return deterministic
    # per-task accuracies where task 0 rises after task 1 (0.5 -> 1.0) then drops to 0.25.
    x_dummy = torch.zeros(4, 4)
    y_dummy = torch.zeros(4, dtype=torch.long)
    tasks = [
        (x_dummy + float(i), y_dummy, x_dummy + float(i), y_dummy)
        for i in range(3)
    ]
    # Evaluation order per spec:
    #   after t=0: eval [0]       -> [0.5]
    #   after t=1: eval [0, 1]    -> [1.0, 0.75]
    #   after t=2: eval [0, 1, 2] -> [0.25, 0.5, 1.0]
    # True forgetting = ((1.0 - 0.25) + (0.75 - 0.5)) / 2 = 0.5
    # Old buggy code (initial peak 0.5 for task 0) gave ((0.5 - 0.25) + (0.75 - 0.5)) / 2 = 0.25
    acc_schedule = {
        (0, 0): 2,
        (1, 0): 4, (1, 1): 3,
        (2, 0): 1, (2, 1): 2, (2, 2): 4,
    }
    state = {"step": -1}

    orig_wake = sleep.WakeSleepConsolidationOp.wake_learn_episode
    orig_sleep = sleep.WakeSleepConsolidationOp.sleep_consolidate

    def fake_wake(self, X, Y, *args, **kwargs):
        state["step"] = (state["step"] + 1) % 3
        return {"total_potentiation_energy": 0.0}

    def fake_sleep(self, *args, **kwargs):
        return {}

    def fake_forward(self, x, use_fast_memory=True):
        if state["step"] < 0:
            return torch.zeros(x.size(0), 2, device=x.device)
        task_id = int(round(float(x[0, 0].item())))
        n_correct = acc_schedule[(state["step"], task_id)]
        logits = torch.zeros(x.size(0), 2, device=x.device)
        logits[:n_correct, 0] = 1.0
        logits[n_correct:, 1] = 1.0
        return logits

    monkeypatch.setattr(sleep.WakeSleepConsolidationOp, "wake_learn_episode", fake_wake)
    monkeypatch.setattr(sleep.WakeSleepConsolidationOp, "sleep_consolidate", fake_sleep)
    monkeypatch.setattr(sleep.WakeSleepConsolidationOp, "forward", fake_forward)

    # Also skip Adam updates for wake_only_sgd so only our controlled schedule matters.
    monkeypatch.setattr(torch.optim.Adam, "step", lambda self, closure=None: None)
    monkeypatch.setattr(
        sleep.WakeSleepConsolidationOp,
        "forward_neocortex",
        lambda self, x: torch.zeros(x.size(0), 2, device=x.device, requires_grad=True),
    )

    summary = sleep.run_wake_sleep_continual_learning_benchmark(
        tasks=tasks, d_in=4, n_classes=2,
        device=torch.device("cpu"), n_nrem_steps=0, seed=111, verbose=False,
    )
    assert summary["full_wake_sleep"]["forgetting"] == pytest.approx(0.5)
    assert orig_wake is not None and orig_sleep is not None


# ---------------------------------------------------------------------------
# #112: corticospinal benchmark passes `epochs` to BOTH Task A and Task B
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("epochs", [0, 3])
def test_issue_112_corticospinal_benchmark_uses_epochs_for_both_tasks(
    monkeypatch, epochs: int
) -> None:
    calls = {"count": 0}
    orig_step = torch.optim.Adam.step

    def count_step(self, closure=None):
        calls["count"] += 1
        return orig_step(self, closure=closure)

    monkeypatch.setattr(torch.optim.Adam, "step", count_step)
    summary = spinal.run_delayed_corticospinal_control_benchmark(
        device=torch.device("cpu"), epochs=epochs, seed=112, verbose=False
    )
    # 3 modes * 2 tasks (Mackey-Glass + Long-Delay Reflex) * epochs
    assert calls["count"] == 3 * 2 * epochs
    assert len(summary) == 3
