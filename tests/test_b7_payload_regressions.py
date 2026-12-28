"""B7 载荷状态、图、检索与迭代边界回归。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.payload import payload_core as core  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import payload_survival as survival  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_ecology as ecology  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_lineage as lineage  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_operator as host  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_recombination as recombination  # noqa: E402
from hybrid_moa_vl_operator_suite.payload import viral_spatial as spatial  # noqa: E402


def test_issue_084_default_spatial_world_has_adjacency() -> None:
    world = spatial.initial_world()
    assert "adjacency" in world
    spatial.step(world)


def test_issue_085_bool_false_and_int_zero_are_equivalent() -> None:
    operator = host.ViralHostOperator()
    state = operator.initial_state(2)
    coupling = operator.delivery_matrix(2)
    bool_out, _ = operator.forward(state, coupling, isolated=np.array([False, False]))
    int_out, _ = operator.forward(state, coupling, isolated=np.array([0, 0]))
    np.testing.assert_allclose(bool_out, int_out)


def test_issue_086_seed_slot_count_behavior_is_preserved() -> None:
    for pool_size, expected in ((1, 5), (2, 5), (5, 5), (8, 8)):
        assert int(lineage.initial_world(pool_size=pool_size)["pool"].alive.sum()) == expected


def test_issue_087_lineage_cycle_is_detected() -> None:
    pool = lineage.Pool(np.random.default_rng(0), count=2)
    pool.parent[0] = 1
    pool.parent[1] = 0
    with pytest.raises(ValueError, match="cycle|cyclic|loop|循环"):
        lineage.lineage_depth(pool, 0)


def test_issue_088_integer_ecology_state_is_promoted() -> None:
    world = ecology.make_world(platforms=1, hosts=4)
    world["state"] = world["state"].astype(np.int64)
    ecology.step(world)
    assert np.issubdtype(world["state"].dtype, np.floating)
    assert np.isfinite(world["state"]).all()


def test_issue_089_ecology_guard_floor_is_enforced() -> None:
    world = ecology.make_world(platforms=1, hosts=4)
    world["guard"][:] = 0.8
    for _ in range(5):
        ecology.step(world, guard_floor=0.8)
    assert float(world["guard"].min()) >= 0.8 - 1e-12


def test_issue_090_composition_rejects_extra_channels() -> None:
    with pytest.raises(ValueError, match="channel|strain|shape|match"):
        ecology.composition(np.ones((2, 4), dtype=np.float64))


def test_issue_091_two_node_ring_is_normalized() -> None:
    matrix = host.ViralHostOperator.delivery_matrix(2, kind="ring")
    np.testing.assert_allclose(matrix.sum(axis=0), np.ones(2))


def test_issue_092_small_graph_constructors_are_safe() -> None:
    assert core.scalefree(1).shape == (1, 1)
    assert core.community(2).shape == (2, 2)
    for count in (2, 3):
        matrix = host.ViralHostOperator.delivery_matrix(count, kind="random")
        assert matrix.shape == (count, count)
        assert np.isfinite(matrix).all()


def test_issue_093_non_integer_steps_are_rejected() -> None:
    operator = host.ViralHostOperator()
    state = operator.initial_state(1)
    with pytest.raises(ValueError, match="steps|integer"):
        operator.simulate(state, steps=1.9)


def test_issue_094_edge_order_is_frozen_at_construction() -> None:
    edges = list(host.DEFAULT_EDGES)
    operator = host.ViralHostOperator(edges=edges)
    before = operator._apply_interventions({"ingress": 2.0})
    edges.reverse()
    after = operator._apply_interventions({"ingress": 2.0})
    np.testing.assert_allclose(before, after)


def test_issue_095_chunk_retrieval_keeps_tail() -> None:
    chunks = survival.chunk(["a b c d e"], size=2)
    assert chunks[-1][2] == ["e"]


def test_issue_096_negative_retrieval_limits_are_rejected() -> None:
    documents = ["a b c d e"]
    with pytest.raises(ValueError, match="budget|non-negative|positive"):
        survival.assemble(documents, ["a"], size=2, top_k=1, budget=-1)
    with pytest.raises(ValueError, match="top_k|non-negative|positive"):
        survival.assemble(documents, ["a"], size=2, top_k=-1, budget=2)


def test_issue_097_bisect_without_solution_is_rejected() -> None:
    with pytest.raises(ValueError, match="solution|target|bracket|无解"):
        core.bisect(lambda _x: 0.0, 0.0, 1.0, 0.5)


def test_issue_098_deterministic_entropy_is_nonnegative() -> None:
    assert core.shannon(np.array([1.0, 0.0])) >= 0.0


@pytest.mark.parametrize(
    "world_factory,step_fn",
    [
        (lineage.initial_world, lineage.step),
        (recombination.initial_world, recombination.step),
        (spatial.initial_world, spatial.step),
    ],
)
def test_issue_099_zero_dt_keeps_auxiliary_state(world_factory, step_fn) -> None:
    world = world_factory()
    before = world["output"].copy()
    step_fn(world, dt=0.0)
    np.testing.assert_allclose(world["output"], before)
