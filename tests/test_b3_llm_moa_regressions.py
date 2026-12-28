"""B3 语言模型、混合算子与融合内核回归。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import (  # noqa: E402
    llm_hierarchy_operators as llm,
)
from hybrid_moa_vl_operator_suite.moa_operators import moa_operators as moa  # noqa: E402
from hybrid_moa_vl_operator_suite.moa_triton_kernels import (  # noqa: E402
    moa_triton_kernels as kernels,
)


def _llm_config() -> llm.LLMHierarchyConfig:
    return llm.LLMHierarchyConfig(
        vocab_size=64,
        dim=32,
        ffn_dim=64,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        flash_min_len=192,
    )


def test_issue_027_negative_token_ids_are_rejected() -> None:
    config = _llm_config()
    model = llm.LLMHierarchyOperator(config)
    ids = torch.tensor([[-1, 63]])

    with pytest.raises((IndexError, ValueError), match="token|ids|range|索引"):
        model(ids)

    table = np.zeros((config.vocab_size, config.dim), dtype=np.float64)
    with pytest.raises((IndexError, ValueError), match="token|ids|range|索引"):
        llm.np_embedding_forward(np.array([[-1, 63]]), table, config)


def test_issue_029_half_precision_negative_fill_is_not_valid() -> None:
    model = llm.LLMHierarchyOperator(_llm_config()).to(dtype=torch.float16).eval()
    padded = torch.tensor([[1, 2, 0]])
    mask = torch.tensor([[0.0, 0.0, -65504.0]], dtype=torch.float16)
    reference = model.generate(
        torch.tensor([[1, 2]]), max_new_tokens=3, greedy=True
    )

    generated = model.generate(
        padded,
        max_new_tokens=3,
        greedy=True,
        attention_mask=mask,
    )
    assert torch.equal(generated[:, -3:], reference[:, -3:])


def test_issue_030_right_padding_does_not_change_other_rows() -> None:
    model = llm.LLMHierarchyOperator(_llm_config()).eval()
    rows = [torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5]])]
    solo = [
        model.generate(row, max_new_tokens=3, greedy=True)[0, -3:]
        for row in rows
    ]
    batch = torch.tensor([[1, 2, 3], [4, 5, 0]])
    mask = torch.tensor([[True, True, True], [True, True, False]])

    generated = model.generate(
        batch,
        max_new_tokens=3,
        greedy=True,
        attention_mask=mask,
    )[:, -3:]
    assert torch.equal(generated[0], solo[0])
    assert torch.equal(generated[1], solo[1])

    # Internal mask gaps combined with adding a right-padded row stay identical.
    ids_gap = torch.tensor([[1, 0, 3, 4], [5, 6, 0, 8]])
    mask_gap = torch.tensor([[True, False, True, True], [True, True, False, True]])
    gen_base = model.generate(ids_gap, max_new_tokens=3, greedy=True, attention_mask=mask_gap)[:, -3:]
    ids_pad = torch.tensor([[1, 0, 3, 4, 0], [5, 6, 0, 8, 0], [9, 10, 0, 0, 0]])
    mask_pad = torch.tensor(
        [
            [True, False, True, True, False],
            [True, True, False, True, False],
            [True, True, False, False, False],
        ]
    )
    gen_pad = model.generate(ids_pad, max_new_tokens=3, greedy=True, attention_mask=mask_pad)[:2, -3:]
    assert torch.equal(gen_base, gen_pad)


def test_issue_028_float_mask_with_half_model_is_supported() -> None:
    model = llm.LLMHierarchyOperator(_llm_config()).to(dtype=torch.float16).eval()
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)

    logits, _ = model(ids, attention_mask=mask)
    assert logits.dtype == torch.float16
    assert torch.isfinite(logits).all()


def test_issue_031_cached_decode_matches_full_sequence() -> None:
    model = llm.LLMHierarchyOperator(_llm_config()).double().eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    reference, _ = model(ids)

    caches = model.init_kv_cache(1, 8, ids.device, dtype=torch.float64)
    _, caches = model(ids[:, :4], caches)
    decoded, _ = model(ids[:, 4:], caches)
    torch.testing.assert_close(decoded, reference[:, 4:], rtol=0.0, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for flash attention")
def test_issue_033_flash_attention_rejects_mismatched_qk_lengths() -> None:
    q = torch.randn(1, 4, 8, 16, device="cuda")
    k = torch.randn(1, 2, 9, 16, device="cuda")
    v = torch.randn(1, 2, 9, 16, device="cuda")

    with pytest.raises(ValueError, match="length|shape|q|k"):
        llm._FlashAttention.apply(q, k, v)


def test_issue_035_return_state_does_not_force_causal() -> None:
    operator = moa.CrossModalVisionLanguageFusionSubOp(
        d_model=8,
        num_anchors=2,
        causal=False,
    ).eval()
    visual = torch.randn(2, 8, 8)
    text = torch.randn(2, 8, 8)

    reference = operator.forward_from_projected(visual, text)
    with_state, state = operator.forward_from_projected(
        visual,
        text,
        return_state=True,
    )
    torch.testing.assert_close(with_state, reference)
    assert state is None


def test_issue_036_grid_larger_than_sequence_is_rejected() -> None:
    operator = moa.CrossModalVisionLanguageFusionSubOp(
        d_model=8,
        num_anchors=2,
        spatial_conv_kernel=3,
    ).eval()
    visual = torch.randn(2, 8, 8)
    text = torch.randn(2, 8, 8)

    with pytest.raises(ValueError, match="grid|shape|length|sequence"):
        operator.forward_from_projected(visual, text, grid_hw=(3, 3))


def test_issue_037_cross_modal_batch_mismatch_is_rejected() -> None:
    operator = moa.CrossModalVisionLanguageFusionSubOp(
        d_model=8,
        num_anchors=2,
    ).eval()
    visual = torch.randn(1, 8, 8)
    text = torch.randn(2, 8, 8)

    with pytest.raises(ValueError, match="batch|shape|match"):
        operator.forward_from_projected(visual, text)


def test_issue_038_zero_window_is_rejected() -> None:
    q = np.ones((1, 2, 3, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="window|positive"):
        moa.NumpyMoAOperatorKernels.mixture_of_attention_forward(
            q,
            q,
            q,
            window_size=0,
        )


def test_issue_039_invalid_modes_are_rejected() -> None:
    with pytest.raises(ValueError, match="proposer_mode"):
        moa.MoAOperatorConfig(proposer_mode="heterogenus")
    with pytest.raises(ValueError, match="aggregator_mode"):
        moa.MoAOperatorConfig(aggregator_mode="low_rank_concatt")


def test_issue_041_topk_branch_index_is_validated_before_launch(monkeypatch) -> None:
    proposals = torch.randn(1, 2, 1, 8)
    topk_idx = torch.tensor([[[2]]], dtype=torch.long)
    topk_weights = torch.ones(1, 1, 1)

    class FailKernel:
        def __getitem__(self, _grid):
            raise AssertionError("invalid branch index reached the kernel launch")

    monkeypatch.setattr(kernels, "persistent_moa_norm_sparse_topk_megakernel", FailKernel())
    with pytest.raises(ValueError, match="topk|branch|range|index"):
        kernels.launch_persistent_moa_megakernel_triton(
            proposals,
            torch.ones(8),
            torch.ones(2, 8),
            topk_idx,
            topk_weights,
        )
