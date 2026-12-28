"""B11 独立算子实质契约回归：计量更新律、包级独立性、联合连续半群与状态输入域。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# --------------------------------------------------------------------------- #
# 1. 载荷算子计量更新律：F_e = -1 在源、+gain 在目标（包括流出 target=None）
# --------------------------------------------------------------------------- #
def test_payload_incidence_matrix_follows_metering_definition() -> None:
    from hybrid_moa_vl_operator_suite.payload import viral_operator as vo

    op = vo.ViralHostOperator()
    for ei, edge in enumerate(op._edges):
        expected = np.zeros(vo.STATE_COUNT, dtype=np.float64)
        if edge.source is not None:
            expected[vo.INDEX[edge.source]] -= 1.0
        if edge.target is not None:
            expected[vo.INDEX[edge.target]] += edge.gain
        np.testing.assert_array_equal(op._inc[ei], expected, err_msg=edge.name)


def test_payload_amplification_and_outflow_dynamics() -> None:
    from hybrid_moa_vl_operator_suite.payload import viral_operator as vo

    # 仅保留复制边（gain=3.0）：源 capacity 消耗 1 份，目标 payload 增加 3 份。
    rep_edge = next(e for e in vo.DEFAULT_EDGES if e.name == "replication")
    op_rep = vo.ViralHostOperator(edges=(rep_edge,))
    state = np.zeros((1, vo.STATE_COUNT), dtype=np.float64)
    state[0, vo.INDEX["capacity"]] = 1.0
    state[0, vo.INDEX["payload"]] = 0.5
    state[0, vo.INDEX["tool"]] = 1.0
    flux = op_rep._flux(
        state,
        op_rep._base_rates,
        op_rep.delivery_matrix(1),
        0.0,
        np.zeros(1, dtype=bool),
    )
    cap_delta = float(flux[0, vo.INDEX["capacity"]])
    pay_delta = float(flux[0, vo.INDEX["payload"]])
    assert cap_delta < 0.0
    assert pay_delta == pytest.approx(-3.0 * cap_delta, rel=1e-12)

    # 仅保留流出边（target=None, gain=0.0）：output_decay / inbound_decay 必须为严格负流出。
    for name in ("output_decay", "inbound_decay"):
        edge = next(e for e in vo.DEFAULT_EDGES if e.name == name)
        op_out = vo.ViralHostOperator(edges=(edge,))
        st = np.zeros((1, vo.STATE_COUNT), dtype=np.float64)
        st[0, vo.INDEX[edge.source]] = 0.8
        f_out = op_out._flux(
            st,
            op_out._base_rates,
            op_out.delivery_matrix(1),
            0.0,
            np.zeros(1, dtype=bool),
        )
        assert float(f_out[0, vo.INDEX[edge.source]]) == pytest.approx(-edge.rate * 0.8, rel=1e-12)


# --------------------------------------------------------------------------- #
# 2. 包级独立性：按需导入，无关模块故障不阻断当前算子
# --------------------------------------------------------------------------- #
def test_importing_one_operator_does_not_load_unrelated_modules() -> None:
    code = """
import sys
import hybrid_moa_vl_operator_suite.spin_chirality.operator as spin_op
loaded = [
    m for m in sys.modules
    if m.startswith("hybrid_moa_vl_operator_suite.")
    and m.count(".") >= 2
]
assert len(loaded) == 1, f"unexpected modules loaded: {sorted(loaded)}"
assert loaded == ["hybrid_moa_vl_operator_suite.spin_chirality.operator"], loaded
assert not any("moa_operators" in m or "payload" in m for m in sys.modules)
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_unrelated_module_failure_does_not_break_operator_import() -> None:
    code = """
import sys

class BreakUnrelated:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("hybrid_moa_vl_operator_suite.moa_operators") or (
            fullname.startswith("hybrid_moa_vl_operator_suite.nbsc_omega_operator")
        ):
            raise RuntimeError(f"simulated failure in {fullname}")
        return None

sys.meta_path.insert(0, BreakUnrelated())
from hybrid_moa_vl_operator_suite.payload import viral_operator
from hybrid_moa_vl_operator_suite.spin_chirality import operator as spin_op
assert viral_operator.ViralHostOperator().state_count == 13
assert hasattr(spin_op, "su2_exp")
loaded_payload = [
    m for m in sys.modules
    if m.startswith("hybrid_moa_vl_operator_suite.payload.")
]
assert set(loaded_payload) <= {
    "hybrid_moa_vl_operator_suite.payload.viral_operator",
    "hybrid_moa_vl_operator_suite.payload.payload_core",
}, loaded_payload
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# --------------------------------------------------------------------------- #
# 3. WPDU 连续半群：联合生成元保证异生成元下的完整复合律与非扩张性
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "scale_a,scale_b,gamma,logit",
    [
        (0.0, 0.0, 0.0, 0.0),
        (1.0, 1.0, 0.0, 0.5),
        (1.0, 0.0, 0.0, 0.0),
        (1.0, -0.7, 0.2, 0.8),
        (0.6, 1.3, 0.1, -0.9),
    ],
)
def test_continuous_semigroup_whole_layer_composition_unequal_generators(
    scale_a: float, scale_b: float, gamma: float, logit: float
) -> None:
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
        cross_modal_semigroup as cm,
    )

    d = 6
    cfg = cm.CrossModalSemigroupConfig(
        shared_dim=d,
        lindblad_gamma=gamma,
        mix_mode="continuous",
    )
    layer = cm.CrossModalSemigroupLayer(cfg).double()
    gen_a = torch.arange(d * d, dtype=torch.float64).reshape(d, d)
    gen_a = (gen_a - gen_a.T) / gen_a.norm()
    gen_b = torch.sin(torch.arange(d * d, dtype=torch.float64).reshape(d, d))
    gen_b = (gen_b - gen_b.T) / gen_b.norm()
    with torch.no_grad():
        layer.mix_logit.fill_(logit)
        layer.skew_a.copy_(scale_a * gen_a)
        layer.skew_b.copy_(scale_b * (gen_a if scale_a == scale_b else gen_b))

    eye = torch.eye(2 * d, dtype=torch.float64)

    def step(x: torch.Tensor, t: float) -> torch.Tensor:
        return torch.cat(layer(x[:, :d], x[:, d:], dt=t), dim=-1)

    zero_err = float((step(eye, 0.0) - eye).detach().abs().max())
    comp_err = float((step(step(eye, 0.25), 0.5) - step(eye, 0.75)).detach().abs().max())
    assert zero_err < 1e-13
    assert comp_err < 1e-12

    op_mat = step(eye, 0.75)
    spectral_norm = float(torch.linalg.svdvals(op_mat)[0].detach())
    assert spectral_norm <= float(np.exp(-gamma * 0.75)) + 1e-12

    # 反向梯度有限
    x_in = torch.randn(2, d, dtype=torch.float64, requires_grad=True)
    y_in = torch.randn(2, d, dtype=torch.float64, requires_grad=True)
    oa, ob = layer(x_in, y_in, dt=0.4)
    (oa.square().sum() + ob.square().sum()).backward()
    assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
    assert y_in.grad is not None and torch.isfinite(y_in.grad).all()
    for p in layer.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


# --------------------------------------------------------------------------- #
# 4. 状态输入域：InfoState 与边界适配器拒绝非有限值与非法形状
# --------------------------------------------------------------------------- #
def test_infostate_and_adapters_reject_nonfinite_inputs() -> None:
    from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import (
        cross_modal_semigroup as cm,
    )

    for bad_val in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            cm.InfoState(state=np.array([bad_val, 1.0]))
        with pytest.raises(ValueError, match="finite"):
            cm.InfoState(state=np.array([1.0, 2.0]), private_fiber=np.array([bad_val]))
        with pytest.raises(ValueError, match="finite"):
            cm.InfoState(
                state=np.array([1.0, 2.0]),
                metric=np.array([[bad_val, 0.0], [0.0, 1.0]]),
            )
        with pytest.raises(ValueError, match="finite"):
            cm.adapt_continuous_field_to_info_state_np(
                np.ones((1, 2)),
                np.array([[bad_val, 1.0]]),
            )
        with pytest.raises(ValueError, match="finite"):
            cm.adapt_continuous_field_to_info_state_np(
                np.ones((1, 2)),
                np.ones((1, 2)),
                np.array([[bad_val, 0.0]]),
            )
        with pytest.raises(ValueError, match="finite"):
            cm.adapt_discrete_event_to_info_state_np(
                np.array([0.5, 0.5]),
                np.array([[bad_val, 1.0]]),
            )
        with pytest.raises(ValueError, match="finite"):
            cm.adapt_discrete_event_to_info_state_np(
                np.array([0.5, 0.5]),
                np.ones((1, 2)),
                np.array([[bad_val, 0.0]]),
            )

    with pytest.raises(ValueError, match="1D|shape"):
        cm.InfoState(state=np.array([1.0, 2.0]), private_fiber=np.ones((2, 1)))
    with pytest.raises(ValueError, match="2D|square|shape"):
        cm.InfoState(state=np.array([1.0, 2.0]), metric=np.ones((3, 3)))

    layer = cm.CrossModalSemigroupLayer(
        cm.CrossModalSemigroupConfig(shared_dim=2, dt=0.0, lindblad_gamma=0.0, mix_mode="continuous")
    ).double()
    good = torch.ones(1, 2, dtype=torch.float64)
    bad = torch.tensor([[float("nan"), 1.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="finite"):
        layer(bad, good, dt=0.0)
    with pytest.raises(ValueError, match="finite"):
        layer(good, bad, dt=0.0)


# --------------------------------------------------------------------------- #
# 5. 续审报告补充：残差语义分离、根包无环境副作用/无静默重名导出、NBSC 输入域
# --------------------------------------------------------------------------- #
def test_payload_residual_properties_distinguish_increment_and_implicit_residual() -> None:
    from hybrid_moa_vl_operator_suite.payload import viral_operator as vo

    # 报告标量控制实验：仅保留容量恢复项，初态 capacity=0.5，步长 dt=1.0。
    op = vo.ViralHostOperator(edges=())
    state = np.zeros((1, vo.STATE_COUNT), dtype=np.float64)
    state[0, vo.INDEX["capacity"]] = 0.5
    out, ok = op.forward(state, dt=1.0)
    assert ok is True
    assert op.last_converged is True
    # 动力学增量 ||dt*F(q)||_inf 约为 0.065217，而投影/隐式方程残差 << 1e-11。
    assert op.last_unprojected_residual == pytest.approx(op.last_dynamics_increment_norm)
    assert op.last_unprojected_residual > 0.05
    assert op.last_projection_residual < op.tolerance
    assert op.last_implicit_residual < 1e-11
    assert float(out[0, vo.INDEX["capacity"]]) == pytest.approx(
        (0.5 + op.capacity_rate * op.capacity_target) / (1.0 + op.capacity_rate),
        rel=1e-11,
    )


def test_root_package_has_no_env_side_effect_or_silent_duplicate_exports() -> None:
    code = """
import os, sys
os.environ.pop("TRITON_DEFAULT_FP_FUSION", None)
import hybrid_moa_vl_operator_suite as pkg
assert "TRITON_DEFAULT_FP_FUSION" not in os.environ, "root package mutated process env"
names = pkg.__all__
assert "HAS_TORCH" not in names and "RMSNorm" not in names, "ambiguous names silently exported"
assert "ViralHostOperator" in names and "Edge" in names
for sym in ("HAS_TORCH", "RMSNorm"):
    try:
        getattr(pkg, sym)
    except AttributeError as exc:
        assert "ambiguous" in str(exc).lower() or "explicit" in str(exc).lower(), str(exc)
    else:
        raise AssertionError(f"expected AttributeError for ambiguous symbol {sym}")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_nbsc_rejects_nonfinite_inputs_and_out_of_range_uniforms() -> None:
    from hybrid_moa_vl_operator_suite.nbsc_omega_operator.nbsc_omega_operator import (
        NBSCOperator,
    )

    op = NBSCOperator()
    state = op.initial_state(2)
    drive = torch.zeros(2, op.neuron_count)
    load = torch.zeros(2, op.segments)

    for bad in (float("nan"), float("inf"), float("-inf")):
        bad_drive = drive.clone()
        bad_drive[0, 0] = bad
        with pytest.raises(ValueError, match="finite"):
            op(state, bad_drive, load)

        bad_load = load.clone()
        bad_load[0, 0] = bad
        with pytest.raises(ValueError, match="finite"):
            op(state, drive, bad_load)

        bad_gate = torch.ones(2, op.edge_count)
        bad_gate[0, 0] = bad
        with pytest.raises(ValueError, match="finite"):
            op(state, drive, load, send_gate=bad_gate)
        with pytest.raises(ValueError, match="finite"):
            op(state, drive, load, receive_gate=bad_gate)

    bad_state_v = state.voltage.clone()
    bad_state_v[0, 0] = float("nan")
    bad_state = state._replace(voltage=bad_state_v) if hasattr(state, "_replace") else type(state)(
        **{**state.__dict__, "voltage": bad_state_v}
    )
    with pytest.raises(ValueError, match="finite"):
        op(bad_state, drive, load)

    for out_of_range in (-0.1, 1.1, float("nan")):
        su = torch.full((2, op.neuron_count), 0.5)
        su[0, 0] = out_of_range
        with pytest.raises(ValueError, match="\\[0, 1\\]|finite"):
            op(state, drive, load, spike_uniform=su)

        ru = torch.full((2, op.edge_count, op.release_sites), 0.5)
        ru[0, 0, 0] = out_of_range
        with pytest.raises(ValueError, match="\\[0, 1\\]|finite"):
            op(state, drive, load, release_uniform=ru)
