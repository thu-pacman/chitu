# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

# Tests of the act-scale storage-format machinery: the classifier, the
# blockfp8 format predicate, and the packed-UE8M0 route through the expert
# machinery (quantization layout, expert-block scatter, grouped GEMM
# equivalence with the FP32 route, and the fused-experts end to end path).

import pytest
import torch

from chitu.scale_format import ActScaleFormat, classify_act_scale
from chitu.utils import ceil_div

from chitu.optdep import deep_gemm, triton

from chitu.device_type import has_native_fp8, is_nvidia

# `is_nvidia()` first: on NPU/GCU the torch.cuda compat shims report
# `is_available() == True` but `get_device_capability() is None`.
_sm100 = is_nvidia() and torch.cuda.get_device_capability()[0] == 10
_requires_sm100_deepgemm = pytest.mark.skipif(
    not (_sm100 and deep_gemm), reason="requires an SM100 GPU with DeepGEMM"
)
_requires_cuda_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and triton),
    reason="requires a GPU with Triton",
)


def test_classify_act_scale():
    # FP32: plain per-token-group scales.
    fp32 = torch.zeros(8, 4, dtype=torch.float32)
    assert classify_act_scale(fp32) is ActScaleFormat.FLOAT32

    # Packed UE8M0: MN-major TMA-aligned (quant kernels, scatter) ...
    mn, packed_sf_k = 8, 3
    aligned_mn = ceil_div(mn, 4) * 4
    packed_mn_major = torch.zeros(
        packed_sf_k * aligned_mn, dtype=torch.int32
    ).as_strided((mn, packed_sf_k), (1, aligned_mn))
    assert classify_act_scale(packed_mn_major) is ActScaleFormat.PACKED_UE8M0

    # ... and row-major contiguous (DeepEP normal dispatch receive).
    packed_row_major = torch.zeros(8, 3, dtype=torch.int32)
    assert classify_act_scale(packed_row_major) is ActScaleFormat.PACKED_UE8M0

    # Packed UE8M0: 3-D per-expert (masked layout, DeepEP low-latency).
    packed_per_expert = torch.zeros(2, 8, 3, dtype=torch.int32)
    assert classify_act_scale(packed_per_expert) is ActScaleFormat.PACKED_UE8M0

    # Anything else is rejected loudly.
    with pytest.raises(TypeError, match="2-D"):
        classify_act_scale(torch.zeros(8, dtype=torch.float32))
    with pytest.raises(TypeError, match="dtype"):
        classify_act_scale(torch.zeros(8, 4, dtype=torch.uint8))
    with pytest.raises(TypeError, match="dtype"):
        classify_act_scale(torch.zeros(8, 4, dtype=torch.bfloat16))


@_requires_cuda_triton
def test_blockfp8_act_scale_format_conditions():
    from chitu.ops.quant.blockfp8.matmul import blockfp8_act_scale_format

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        fmt = blockfp8_act_scale_format(
            weight_round_scale_to_pow2=True,
            act_round_scale_to_pow2=True,
            scale_block_shape=[128, 128],
        )
        if _sm100 and deep_gemm:
            assert fmt is ActScaleFormat.PACKED_UE8M0
        else:
            assert fmt is ActScaleFormat.FLOAT32

        # Every condition the DeepGEMM selection checks must hold for packed
        # scales: a violation on either side routes the chain to Triton,
        # which reads FP32 scales only.
        assert (
            blockfp8_act_scale_format(
                weight_round_scale_to_pow2=False,
                act_round_scale_to_pow2=True,
                scale_block_shape=[128, 128],
            )
            is ActScaleFormat.FLOAT32
        )
        assert (
            blockfp8_act_scale_format(
                weight_round_scale_to_pow2=True,
                act_round_scale_to_pow2=False,
                scale_block_shape=[128, 128],
            )
            is ActScaleFormat.FLOAT32
        )
        assert (
            blockfp8_act_scale_format(
                weight_round_scale_to_pow2=True,
                act_round_scale_to_pow2=True,
                scale_block_shape=[64, 64],
            )
            is ActScaleFormat.FLOAT32
        )
        # No block-quantized weights: not the 128x128 blockfp8 layout.
        assert (
            blockfp8_act_scale_format(
                weight_round_scale_to_pow2=True,
                act_round_scale_to_pow2=True,
                scale_block_shape=None,
            )
            is ActScaleFormat.FLOAT32
        )
    finally:
        torch.set_default_dtype(old_dtype)


def _padded_token_counts(token_to_expert_indices, num_experts, block_size):
    counts = torch.bincount(
        token_to_expert_indices.flatten().to(torch.int64), minlength=num_experts
    ).to(torch.int32)
    return ((counts + block_size - 1) // block_size) * block_size


@_requires_cuda_triton
@pytest.mark.skipif(not has_native_fp8(), reason="requires native FP8")
def test_expert_block_scatter_packed_scale_rows():
    """The expert-block scatter must move packed-UE8M0 scale rows exactly like
    FP32 rows, into the MN-major TMA-aligned destination layout.

    `hidden_size` must give at least two packed columns (k / 512 >= 2): the
    scatter's scale copy is stride-driven, and a single column cannot catch a
    wrong column stride."""
    from chitu.ops import (
        blockfp8_act_quant,
        batched_routed_activation_indexed_to_expert_block_permuted_with_scale,
    )
    from chitu.testing import gen_token_to_expert_indices

    num_tokens, hidden_size, num_experts, topk, block_size = 64, 6144, 4, 2, 128
    x = torch.rand(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    x_fp8, scale_packed = blockfp8_act_quant(
        x, scale_block_size=128, round_scale_to_pow2=True, packed_ue8m0=True
    )
    assert classify_act_scale(scale_packed) is ActScaleFormat.PACKED_UE8M0

    token_to_expert_indices = gen_token_to_expert_indices(
        num_tokens, num_experts, topk, "uniform"
    )
    n_tokens_per_expert_padded = _padded_token_counts(
        token_to_expert_indices, num_experts, block_size
    )
    (
        blocked_activation,
        blocked_activation_scale,
        inv,
        block_to_expert_indices,
    ) = batched_routed_activation_indexed_to_expert_block_permuted_with_scale(
        x_fp8,
        scale_packed,
        token_to_expert_indices,
        block_size=block_size,
        num_experts=num_experts,
        n_tokens_per_expert_padded=n_tokens_per_expert_padded,
    )

    n_tokens_padded = int(n_tokens_per_expert_padded.sum())
    packed_sf_k = scale_packed.shape[-1]
    assert blocked_activation_scale.dtype == torch.int32
    blocked_scale_2d = blocked_activation_scale.view(n_tokens_padded, packed_sf_k)
    # The destination is the MN-major, TMA-aligned packed layout.
    assert blocked_scale_2d.stride() == (
        1,
        ceil_div(n_tokens_padded, 4) * 4,
    )

    # Every (token, topk) row of the source scale lands at the row the
    # inverse map points to; the same must hold for the FP8 payload.
    t_idx = (
        torch.arange(num_tokens, device=inv.device)
        .unsqueeze(1)
        .expand(num_tokens, topk)
    )
    mask = inv >= 0
    dst = inv[mask].to(torch.int64)
    src = t_idx[mask]
    assert torch.equal(blocked_scale_2d[dst], scale_packed[src])
    assert torch.equal(
        blocked_activation.view(n_tokens_padded, -1)[dst].view(torch.uint8),
        x_fp8[src].view(torch.uint8),
    )


@_requires_sm100_deepgemm
@pytest.mark.skipif(not has_native_fp8(), reason="requires native FP8")
def test_packed_ue8m0_quant_layout_is_deepgemm_sfa():
    """The packed-UE8M0 quantization output must be exactly DeepGEMM's
    required SFA layout: the transform passes it through unchanged."""
    from chitu.ops import blockfp8_act_quant

    m, k = 96, 512
    x = torch.rand(m, k, dtype=torch.bfloat16, device="cuda")
    _, scale = blockfp8_act_quant(
        x, scale_block_size=128, round_scale_to_pow2=True, packed_ue8m0=True
    )
    transformed = deep_gemm.transform_sf_into_required_layout(
        scale, m, k, (1, 1, 128), is_sfa=True, disable_ue8m0_cast=False
    )
    assert transformed is scale


@_requires_sm100_deepgemm
@pytest.mark.skipif(not has_native_fp8(), reason="requires native FP8")
def test_m_grouped_gemm_packed_vs_fp32_sfa_bit_identical():
    """Both SFA routes feed the GEMM the same UE8M0 exponent values - the
    packed route just skips DeepGEMM's `pack_fp32_into_ue8m0` kernel - so the
    GEMM outputs must be bit-identical."""
    from chitu.ops import blockfp8_act_quant, blockfp8_weight_quant
    from chitu.ops.triton_ops.quant_gemm import tma_align_input_scale

    torch.manual_seed(0)
    # `k` gives 12 packed columns; `m` is exactly one 128-row block so the
    # FP32 route has no padding rows (whose garbage would trip DeepGEMM's
    # pack-kernel assert).
    n, k, m = 256, 6144, 128
    w = torch.randn(1, n, k, dtype=torch.bfloat16, device="cuda") * 0.05
    w_fp8, w_scale = blockfp8_weight_quant(
        w, scale_block_shape=[128, 128], round_scale_to_pow2=True
    )
    w_scale_dg = deep_gemm.transform_sf_into_required_layout(
        w_scale.float(),
        n,
        k,
        num_groups=1,
        disable_ue8m0_cast=False,
        recipe=(1, 128, 128),
        is_sfa=False,
    )
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.5
    x_fp8, s_fp32 = blockfp8_act_quant(
        x, scale_block_size=128, round_scale_to_pow2=True
    )
    x_fp8_packed, s_packed = blockfp8_act_quant(
        x, scale_block_size=128, round_scale_to_pow2=True, packed_ue8m0=True
    )
    assert torch.equal(x_fp8.view(torch.uint8), x_fp8_packed.view(torch.uint8))

    grouped_layout = torch.zeros(m, dtype=torch.int32, device="cuda")
    out_packed = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    out_fp32 = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (x_fp8_packed, s_packed), (w_fp8, w_scale_dg), out_packed, grouped_layout
    )
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (x_fp8, tma_align_input_scale(s_fp32)),
        (w_fp8, w_scale_dg),
        out_fp32,
        grouped_layout,
    )
    torch.testing.assert_close(out_packed, out_fp32)


@_requires_sm100_deepgemm
@pytest.mark.skipif(not has_native_fp8(), reason="requires native FP8")
def test_deepgemm_contiguous_fused_expert_packed_path_matches_reference():
    """The packed route through the fused experts (quant -> expert-block
    scatter -> grouped GEMM -> SiLU-mul -> quant -> grouped GEMM) matches a
    dequantized-torch mirror of the same computation."""
    from chitu.moe.batched_routed_activation import IndexedBatchedRoutedActivation
    from chitu.moe.experts.deepgemm_contiguous import (
        deepgemm_contiguous_fused_expert,
    )
    from chitu.ops import (
        blockfp8_act_quant,
        blockfp8_weight_dequant,
        blockfp8_weight_quant,
    )
    from chitu.testing import gen_token_to_expert_indices

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        torch.manual_seed(0)
        # `k` gives 12 packed columns - the regression coverage for the
        # scatter's column-stride handling.
        num_experts, inter, k = 4, 256, 6144
        n = 2 * inter
        num_tokens, topk, block_size = 32, 2, 128
        w1 = torch.randn(num_experts, n, k, dtype=torch.bfloat16, device="cuda") * 0.05
        w2 = (
            torch.randn(num_experts, k, inter, dtype=torch.bfloat16, device="cuda")
            * 0.05
        )
        w1_fp8, w1_scale = blockfp8_weight_quant(
            w1, scale_block_shape=[128, 128], round_scale_to_pow2=True
        )
        w2_fp8, w2_scale = blockfp8_weight_quant(
            w2, scale_block_shape=[128, 128], round_scale_to_pow2=True
        )
        w1_scale_dg = deep_gemm.transform_sf_into_required_layout(
            w1_scale.float(),
            n,
            k,
            num_groups=num_experts,
            disable_ue8m0_cast=False,
            recipe=(1, 128, 128),
            is_sfa=False,
        )
        w2_scale_dg = deep_gemm.transform_sf_into_required_layout(
            w2_scale.float(),
            k,
            inter,
            num_groups=num_experts,
            disable_ue8m0_cast=False,
            recipe=(1, 128, 128),
            is_sfa=False,
        )

        x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda") * 0.5
        indices = gen_token_to_expert_indices(num_tokens, num_experts, topk, "uniform")
        routed = IndexedBatchedRoutedActivation(
            x,
            indices,
            expected_n_tokens_per_expert=ceil_div(num_tokens * topk, num_experts),
            expert_ids_are_local=True,
        )
        result = deepgemm_contiguous_fused_expert(
            routed,
            w1=w1_fp8,
            w2=w2_fp8,
            activation="silu",
            w1_scale=w1_scale_dg,
            w2_scale=w2_scale_dg,
            block_shape=[128, 128],
            weight_round_scale_to_pow2=True,
            act_round_scale_to_pow2=True,
            global_num_experts=num_experts,
            experts_start_idx=0,
        )

        # The dequantized-torch mirror of the same computation. It reuses the
        # impl's own `silu_and_mul` (a hand-written fp32 silu differs from the
        # Triton kernel by up to one bf16 ULP, which the c2 requantization
        # then amplifies far beyond GEMM accumulation-order noise), so the
        # only remaining mirror-vs-impl divergence is the GEMMs' fp32
        # accumulation order.
        from chitu.lazy import eval_lazy
        from chitu.ops import silu_and_mul

        w1_deq = blockfp8_weight_dequant(
            w1_fp8, w1_scale, scale_block_shape=[128, 128]
        ).float()
        w2_deq = blockfp8_weight_dequant(
            w2_fp8, w2_scale, scale_block_shape=[128, 128]
        ).float()
        x_fp8, x_scale = blockfp8_act_quant(
            x, scale_block_size=128, round_scale_to_pow2=True
        )
        x_deq = x_fp8.float() * x_scale.repeat_interleave(128, dim=1)

        inv = result.token_comma_topk_to_block_x_item_indices
        out_rows = result.blocked_activation.view(-1, k)
        ref = torch.empty(num_tokens, topk, k, dtype=torch.float32, device="cuda")
        for t in range(num_tokens):
            for j in range(topk):
                e = int(indices[t, j])
                c1 = (x_deq[t] @ w1_deq[e].T).to(torch.bfloat16)
                c2 = eval_lazy(silu_and_mul(c1.view(1, -1), impl="triton"))[0]
                c2_fp8, c2_scale = blockfp8_act_quant(
                    c2.view(1, inter), scale_block_size=128, round_scale_to_pow2=True
                )
                c2_deq = c2_fp8.float() * c2_scale.repeat_interleave(128, dim=1)
                ref[t, j] = (c2_deq @ w2_deq[e].T).to(torch.bfloat16).float()

        mask = inv >= 0
        dst = inv[mask].to(torch.int64)
        # The mirror's fp32 GEMM accumulation differs from the kernel's by
        # ordering, and any one-ULP flip in the bf16 c1 can flip a c2
        # quantization block scale - amplified well past element-wise
        # tolerance on those rows. The repo-wide MoE convention covers this:
        # element-wise closeness OR global cosine similarity (as in
        # `test_parallel_moe_block`).
        from chitu.testing import assert_close

        assert_close(
            out_rows[dst].float(),
            ref[mask],
            rtol=2e-2,
            atol=2e-2,
            cos_sim_tol=0.002,
        )
    finally:
        torch.set_default_dtype(old_dtype)
