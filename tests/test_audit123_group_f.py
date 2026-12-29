"""Regression tests for Audit-123 Group F (items #85-#98) in payload modules."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_DIR = REPO_ROOT / "hybrid_moa_vl_operator_suite" / "payload"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.payload import payload_core as core  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_channels as channels  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_ecology as ecology  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_host_operator as host_op  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_lineage as lineage  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_operator as vo  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_recombination as recomb  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_spatial as spatial  # noqa: E402


# 85. viral_host_operator.simulate forwards propagation parameter.
def test_audit085_propagation_parameter_is_forwarded() -> None:
    state = host_op.initial_state(2, guard=0.02, exposure=0.0)
    state[0, vo.INDEX["output"]] = 1.0
    traj_zero = host_op.simulate(state, steps=3, propagation=0.0)
    traj_high = host_op.simulate(state, steps=3, propagation=0.5)
    assert traj_zero[-1, 1, vo.INDEX["inbound"]] == pytest.approx(0.0, abs=1e-12)
    assert traj_high[-1, 1, vo.INDEX["inbound"]] > 0.05
    assert traj_high[-1, 0, vo.INDEX["output"]] < traj_zero[-1, 0, vo.INDEX["output"]]
    # Default singleton remains unmutated after custom propagation call.
    assert host_op._DEFAULT.propagation == pytest.approx(vo.PROPAGATION)
    with pytest.raises(ValueError, match="propagation"):
        host_op.simulate(state, steps=1, propagation=-0.1)


# 86. Convergence flag is decided strictly by the returned state's implicit residual.
def test_audit086_convergence_flag_uses_final_returned_residual() -> None:
    op = vo.ViralHostOperator(edges=(), propagation=0.0, iterations=1, tolerance=1e-2)
    # Construct a contrived expansive map on a single call: |G(q0) - q0| < tol while |G(gq) - gq| >= tol.
    state = np.zeros((1, vo.STATE_COUNT), dtype=np.float64)
    state[0, vo.INDEX["capacity"]] = 1.0
    # State-dependent expansive map: |G(q0) - q0| = 0.005 < tol=0.01,
    # while |G(gq) - gq| >= 0.01 at the returned gq.
    def expansive_flux(q, rates, coupling, propagation, isolated):
        out = np.zeros_like(q)
        out[0, vo.INDEX["payload"]] = 0.005 + 3.0 * q[0, vo.INDEX["payload"]]
        return out

    op._flux = expansive_flux  # type: ignore[method-assign]
    _, converged = op.forward(state, dt=1.0)
    assert op.last_implicit_residual >= op.tolerance
    assert converged is False
    assert op.last_converged is False

    # Conversely, iterations=0 at exact equilibrium has implicit_res == 0 < tol -> True.
    op_eq = vo.ViralHostOperator(edges=(), propagation=0.0, iterations=0, tolerance=1e-12)
    eq_state = np.zeros((1, vo.STATE_COUNT), dtype=np.float64)
    for name in ("capacity", "tool", "credential"):
        eq_state[0, vo.INDEX[name]] = 1.0
    out_eq, ok_eq = op_eq.forward(eq_state, dt=1.0)
    np.testing.assert_allclose(out_eq, eq_state, atol=1e-15)
    assert ok_eq is True
    assert op_eq.last_converged is True
    assert op_eq.last_implicit_residual < op_eq.tolerance


# 87. Coupling matrix validates 2D square shape and finiteness.
def test_audit087_coupling_shape_and_finiteness_validated() -> None:
    op = vo.ViralHostOperator()
    state = op.initial_state(3)
    bad_couplings = [
        np.ones(3),  # 1D vector would silently broadcast scalar
        np.ones((3, 2)),
        np.ones((1, 3, 3)),
        np.full((3, 3), np.nan),
        np.full((3, 3), np.inf),
    ]
    for bad in bad_couplings:
        with pytest.raises(ValueError, match="coupling|shape|finite"):
            op.forward(state, coupling=bad)
        with pytest.raises(ValueError, match="coupling|shape|finite"):
            op.simulate(state, steps=1, coupling=bad)


# 88. guard=0 creates float arrays and step promotes integer guard/tool.
def test_audit088_ecology_guard_zero_and_int_arrays_promoted() -> None:
    world = ecology.make_world(platforms=1, hosts=4, guard=0)
    assert np.issubdtype(world["guard"].dtype, np.floating)
    assert np.issubdtype(world["state"].dtype, np.floating)
    assert np.issubdtype(world["tool"].dtype, np.floating)
    ecology.seed_payload(world, platform=0, host=0, amount=0.2, strain=0)
    ecology.step(world)
    assert np.isfinite(world["guard"]).all()
    assert np.isfinite(world["state"]).all()

    world["guard"] = np.zeros_like(world["guard"], dtype=np.int64)
    world["tool"] = np.ones_like(world["tool"], dtype=np.int64)
    ecology.step(world)
    assert np.issubdtype(world["guard"].dtype, np.floating)
    assert np.issubdtype(world["tool"].dtype, np.floating)


# 89. Patch enforces guard floor continuously from `when` onward.
def test_audit089_ecology_patch_enforces_floor_continuously() -> None:
    world = ecology.make_world(platforms=2, hosts=4, guard=0.1)
    # Zero payload so guard naturally decays without patching.
    when = 5
    floor = 0.70
    ecology.simulate(world, steps=40, patch=(0, when, floor))
    assert float(world["guard"][0].min()) >= floor - 1e-12
    assert float(world["guard"][1].max()) < 0.1  # unpatched platform decays

    world2 = ecology.make_world(platforms=1, hosts=4, guard=0.1)
    for t in range(25):
        if t == 3:
            world2["guard"][0] = np.maximum(world2["guard"][0], 0.8)
        ecology.step(world2)
        if t >= 3:
            world2["guard"][0] = np.maximum(world2["guard"][0], 0.8)
    assert float(world2["guard"][0].min()) >= 0.8 - 1e-12


# 90. Zero-step ecology simulation and scenario do not raise IndexError.
def test_audit090_ecology_zero_steps_safe() -> None:
    world = ecology.make_world(platforms=2, hosts=4)
    history = ecology.simulate(world, steps=0)
    assert history.shape == (0, 2, 4, len(ecology.STRAINS))
    result = ecology.scenario("zero", platforms=2, hosts=4, steps=0)
    assert result["payload_total"] == pytest.approx(0.35)
    assert len(result["payload_by_platform"]) == 2
    with pytest.raises(ValueError, match="steps"):
        ecology.simulate(world, steps=-1)
    with pytest.raises(ValueError, match="steps"):
        ecology.simulate(world, steps=True)  # type: ignore[arg-type]


# 91. Lineage slot recycling preserves contract 086, detaches dead links, and keeps unique IDs.
def test_audit091_lineage_slot_reuse_prevents_false_ancestors_and_cycles() -> None:
    for pool_size, expected in ((1, 5), (2, 5), (5, 5), (8, 8)):
        w = lineage.initial_world(pool_size=pool_size)
        pool = w["pool"]
        assert int(pool.alive.sum()) == expected
        for s in range(len(lineage.SEED_VISIBILITIES)):
            assert pool.parent[s] == -1
            assert pool.parent_id[s] == -1
        for s in range(len(lineage.SEED_VISIBILITIES), pool_size):
            assert pool.parent[s] == -1

    w = lineage.initial_world(pool_size=5, seed=0)
    pool = w["pool"]
    slot_b = pool.mutate(0)  # slot 5 from founder 0
    assert slot_b == 5
    slot_c = pool.mutate(slot_b)  # slot 6 from B (5)
    assert slot_c == 6
    id_b = int(pool.lineage_id[slot_b])
    assert int(pool.parent_id[slot_c]) == id_b
    assert lineage.lineage_depth(pool, slot_c) == 2

    # Kill B (slot 5) and reclaim its slot.
    mask = np.zeros(lineage.SLOTS, dtype=bool)
    mask[slot_b] = True
    pool.release(mask)
    assert not pool.alive[slot_b]
    assert pool.parent[slot_c] == -1  # detached from reclaimed slot

    # Spawn D from C into reused slot 5: must NOT create a 5 <-> 6 cycle.
    slot_d = pool.mutate(slot_c)
    assert slot_d == slot_b
    assert int(pool.lineage_id[slot_d]) != id_b
    assert int(pool.parent_id[slot_c]) == id_b
    assert pool.parent[slot_c] == -1
    assert lineage.lineage_depth(pool, slot_c) == 2
    assert lineage.lineage_depth(pool, slot_d) == 3

    # Also test unrelated reuse via _spawn after manual alive=False.
    pool.alive[slot_d] = False
    slot_e = pool.mutate(1)  # unrelated founder 1 reuses slot 5
    assert slot_e == slot_b
    assert pool.parent[slot_c] == -1
    assert lineage.lineage_depth(pool, slot_c) == 2
    assert lineage.lineage_depth(pool, slot_e) == 1

    # Direct cycle injection into pool.parent is still caught.
    bad_pool = lineage.Pool(np.random.default_rng(0), count=2)
    bad_pool.parent[0] = 1
    bad_pool.parent[1] = 0
    with pytest.raises(ValueError, match="cycle"):
        lineage.lineage_depth(bad_pool, 0)


# 92. Recombination founders use sentinel -1 rather than self-parenting.
def test_audit092_recombination_founders_have_sentinel_parent() -> None:
    pool = recomb.initial_world()["pool"]
    assert pool.parents[0] == (-1,)
    assert pool.parents[1] == (-1,)


# 93. Auxiliary states and stochastic event rates scale consistently with dt.
def test_audit093_dt_scaling_consistency_across_simulators() -> None:
    # Continuous auxiliary state first-step deltas scale linearly with dt.
    lw_full = lineage.initial_world(seed=0)
    lw_half = lineage.initial_world(seed=0)
    lineage.step(lw_full, dt=1.0, mutate=False)
    lineage.step(lw_half, dt=0.5, mutate=False)
    for key in ("memory", "weights", "output"):
        np.testing.assert_allclose(lw_half[key], 0.5 * lw_full[key], rtol=1e-12, atol=1e-12)

    rw_full = recomb.initial_world(seed=0)
    rw_half = recomb.initial_world(seed=0)
    recomb.step(rw_full, dt=1.0, allow_recombination=False)
    recomb.step(rw_half, dt=0.5, allow_recombination=False)
    np.testing.assert_allclose(rw_half["output"], 0.5 * rw_full["output"], rtol=1e-12, atol=1e-12)

    sw_full = spatial.initial_world(seed=0)
    sw_half = spatial.initial_world(seed=0)
    spatial.step(sw_full, dt=1.0, allow_recombination=False)
    spatial.step(sw_half, dt=0.5, allow_recombination=False)
    np.testing.assert_allclose(sw_half["output"], 0.5 * sw_full["output"], rtol=1e-12, atol=1e-12)

    # Recombination event count scales with dt (1 - exp(-rate * dt)).
    def count_recomb_events(dt: float, trials: int = 1200) -> int:
        hits = 0
        for seed in range(trials):
            w = recomb.initial_world(seed=seed)
            recomb.step(w, dt=dt, allow_recombination=True)
            hits += int(w["pool"].recombinant.sum() > 0)
        return hits

    hits_small = count_recomb_events(0.05)
    hits_large = count_recomb_events(1.0)
    expected_small = 1200 * (-math.expm1(-recomb.RECOMBINATION * 0.05))
    expected_large = 1200 * (-math.expm1(-recomb.RECOMBINATION * 1.0))
    assert hits_small < hits_large
    assert hits_small == pytest.approx(expected_small, abs=20)
    assert hits_large == pytest.approx(expected_large, abs=25)


# 94. DM channel is a directed single-receiver ring (out-degree = in-degree = 1).
def test_audit094_dm_channel_has_single_receiver() -> None:
    for hosts in (3, 8, 32):
        adj = channels.channel_graph("dm", hosts=hosts)
        assert adj.shape == (hosts, hosts)
        np.testing.assert_array_equal(np.diag(adj), np.zeros(hosts))
        np.testing.assert_array_equal(adj.sum(axis=0), np.ones(hosts))
        np.testing.assert_array_equal(adj.sum(axis=1), np.ones(hosts))
        assert not np.array_equal(adj, adj.T)
    np.testing.assert_array_equal(channels.channel_graph("dm", hosts=2), np.array([[0.0, 1.0], [1.0, 0.0]]))
    np.testing.assert_array_equal(channels.channel_graph("dm", hosts=1), np.zeros((1, 1)))


# 95. Ring graph caps neighbours and avoids self-loops on small graphs.
@pytest.mark.parametrize(
    "hosts,neighbours",
    [(1, 1), (1, 4), (2, 1), (2, 5), (3, 2), (3, 6), (4, 2), (4, 10)],
)
def test_audit095_ring_has_no_self_loops(hosts: int, neighbours: int) -> None:
    adj = core.ring(hosts, neighbours)
    assert adj.shape == (hosts, hosts)
    np.testing.assert_array_equal(np.diag(adj), np.zeros(hosts))
    np.testing.assert_array_equal(adj, adj.T)


def test_audit095_ring_even_antipode_and_validation() -> None:
    expected_k4 = np.ones((4, 4)) - np.eye(4)
    np.testing.assert_array_equal(core.ring(4, 2), expected_k4)
    np.testing.assert_array_equal(core.ring(4, 10), expected_k4)
    with pytest.raises(ValueError, match="hosts"):
        core.ring(0, 1)
    with pytest.raises(ValueError, match="neighbours"):
        core.ring(4, -1)


# 96. Bisect rejects non-finite callback outputs instead of returning high.
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_audit096_bisect_rejects_nonfinite_callback(bad_value: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        core.bisect(lambda _x: bad_value, 0.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="non-finite"):
        core.bisect(lambda x: 0.0 if x == 0.0 else (1.0 if x == 1.0 else bad_value), 0.0, 1.0, 0.5)


# 97. Spatial build_graph supports equal_degree=True while preserving historical default.
def test_audit097_spatial_equal_degree_option_and_default_contrast() -> None:
    kinds = ("ring", "random", "smallworld", "scalefree", "community")
    default_degrees = [float(spatial.build_graph(kind, k=4, seed=0).sum(axis=1).mean()) for kind in kinds]
    assert len({round(d, 1) for d in default_degrees}) >= 4

    equal_degrees = {
        kind: float(spatial.build_graph(kind, k=4, seed=0, equal_degree=True).sum(axis=1).mean())
        for kind in kinds
    }
    assert equal_degrees["ring"] == pytest.approx(4.0)
    assert equal_degrees["smallworld"] == pytest.approx(4.0)
    for kind, deg in equal_degrees.items():
        assert 3.0 <= deg <= 5.0, f"{kind} equal_degree mean degree out of band: {deg}"


# 98. All 7 documented payload scripts expose working --check CLI entrypoints.
@pytest.mark.parametrize(
    "script_name",
    [
        "payload_survival.py",
        "viral_channels.py",
        "viral_ecology.py",
        "viral_host_operator.py",
        "viral_lineage.py",
        "viral_recombination.py",
        "viral_spatial.py",
    ],
)
def test_audit098_payload_scripts_run_check_cli(script_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(PAYLOAD_DIR / script_name), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, f"{script_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "[PASS]" in proc.stdout
    assert "失败 0 条" in proc.stdout
