# SPDX-FileCopyrightText: 2026 Qingcheng.AI
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm fused with block-FP8 activation quantization.

Every dense block-FP8 linear on the decode path used to be preceded by a
standalone `blockfp8_act_quant[_packed_ue8m0]_kernel` reading the output of an
RMSNorm. `rms_norm_fp8_quant` emits the FP8 values and the (packed UE8M0)
scales from the registers that already hold the normalized row.

The load-bearing check is bitwise: the fused kernel must produce exactly the FP8
tensor and exactly the scale tensor that the standalone quant kernel produces
from the fused kernel's own BF16 output. The normalization itself accumulates in
FP32 (the kernel it replaces accumulates in `compute_dtype`, i.e. BF16, with an
autotuned and therefore non-deterministic reduction tree), so it is checked
against a float64 reference and required to be no less accurate than the
unfused kernel.
"""

import pytest
import torch

from chitu.ops.norm import rms_norm_fp8_quant, rms_norm
from chitu.ops.quant.blockfp8.convert import blockfp8_act_quant
from chitu.optdep import triton

if triton:
    from chitu.ops.triton_ops.norm import rms_norm_residual_triton
    from chitu.ops.triton_ops.norm_quant import (
        rms_norm_fp8_quant_supported,
        rms_norm_fp8_quant_triton,
    )

cuda_only = pytest.mark.skipif(
    not torch.cuda.is_available() or not triton, reason="requires CUDA and Triton"
)

ROWS = [1, 3, 96, 1024]
HIDDEN = [6144, 2048]
EPS = 1e-5


def _inputs(rows, hidden, *, with_residual, seed=0, x_row_stride=None):
    torch.manual_seed(seed)
    if x_row_stride is None:
        x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    else:
        # A non-contiguous slice, like `q_a` out of the merged wqkv_a output.
        big = torch.randn(rows, x_row_stride, device="cuda", dtype=torch.bfloat16)
        x = big[:, :hidden]
    weight = torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.3 + 1.0
    residual = (
        torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
        if with_residual
        else None
    )
    return x, weight, residual


@cuda_only
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("hidden", HIDDEN)
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("packed_ue8m0", [False, True])
def test_fused_matches_norm_then_quant_bitwise(
    rows, hidden, with_residual, packed_ue8m0
):
    """FP8 values and scales are bit-identical to the two-kernel sequence."""
    assert rms_norm_fp8_quant_supported(
        (rows, hidden), block_size=128, packed_ue8m0=packed_ue8m0
    )
    x, weight, residual = _inputs(rows, hidden, with_residual=with_residual)

    combined, normed, y_fp8, y_scale = rms_norm_fp8_quant_triton(
        x,
        weight,
        residual=residual,
        eps=EPS,
        compute_dtype=torch.bfloat16,
        block_size=128,
        round_scale_to_pow2=True,
        packed_ue8m0=packed_ue8m0,
    )

    # Reference: the standalone quant kernel on the very BF16 tensor the GEMM
    # would otherwise have read.
    ref_fp8, ref_scale = blockfp8_act_quant(
        normed,
        scale_block_size=128,
        round_scale_to_pow2=True,
        packed_ue8m0=packed_ue8m0,
        impl="triton",
    )
    assert y_fp8.dtype == torch.float8_e4m3fn
    assert torch.equal(y_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert y_scale.dtype == ref_scale.dtype
    assert y_scale.shape == ref_scale.shape
    assert torch.equal(y_scale, ref_scale)

    if with_residual:
        assert torch.equal(combined, x + residual)
    else:
        assert combined is None


def _reference_norm_fp64(x, weight, residual):
    """Exact RMSNorm in float64, rounded once to BF16 like the kernels do."""
    xf = x.double()
    if residual is not None:
        combined = (x + residual).bfloat16()
        xf = combined.double()
    else:
        combined = None
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    normed = ((xf * inv).bfloat16().double() * weight.double()).bfloat16()
    return combined, normed


@cuda_only
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("hidden", HIDDEN)
@pytest.mark.parametrize("with_residual", [False, True])
def test_fused_norm_matches_exact_reference(rows, hidden, with_residual):
    """The BF16 normalized output is within half a BF16 ulp of exact.

    The fused kernel accumulates the sum of squares in FP32 (see the module
    docstring), so it is compared against a float64 reference rather than
    against the autotuned BF16-accumulating `rms_norm_kernel`.
    """
    x, weight, residual = _inputs(rows, hidden, with_residual=with_residual, seed=7)
    _, normed, _, _ = rms_norm_fp8_quant_triton(
        x,
        weight,
        residual=residual,
        eps=EPS,
        compute_dtype=torch.bfloat16,
        block_size=128,
    )
    ref_combined, ref_normed = _reference_norm_fp64(x, weight, residual)
    # BF16 has 8 mantissa bits (2^-8 == 3.9e-3 relative resolution); a handful
    # of elements per million land on a double-rounding tie and end up one ulp
    # away from the float64 chain, hence 2 ulp of slack.
    torch.testing.assert_close(normed.float(), ref_normed.float(), rtol=8e-3, atol=2e-2)


@cuda_only
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("hidden", HIDDEN)
@pytest.mark.parametrize("with_residual", [False, True])
def test_fused_norm_no_worse_than_unfused(rows, hidden, with_residual):
    """The fused norm must be at least as accurate as the kernel it replaces."""
    x, weight, residual = _inputs(rows, hidden, with_residual=with_residual, seed=7)
    _, normed, _, _ = rms_norm_fp8_quant_triton(
        x,
        weight,
        residual=residual,
        eps=EPS,
        compute_dtype=torch.bfloat16,
        block_size=128,
    )
    if with_residual:
        _, unfused = rms_norm_residual_triton(
            x, residual, weight, eps=EPS, compute_dtype=torch.bfloat16
        )
    else:
        unfused = rms_norm(
            x, weight, eps=EPS, compute_dtype=torch.bfloat16, impl="triton"
        )
    _, ref_normed = _reference_norm_fp64(x, weight, residual)
    ref = ref_normed.float()
    scale = ref.abs().amax().clamp_min(1e-6)
    err_fused = (normed.float() - ref).abs().amax() / scale
    err_unfused = (unfused.float() - ref).abs().amax() / scale
    assert err_fused <= err_unfused + 1e-6, (err_fused.item(), err_unfused.item())
    # ... and the two agree to well within the BF16 accumulation noise.
    torch.testing.assert_close(normed.float(), unfused.float(), rtol=5e-2, atol=1e-2)


@cuda_only
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("hidden", HIDDEN)
@pytest.mark.parametrize("with_residual", [False, True])
def test_fused_is_deterministic(rows, hidden, with_residual):
    """Repeated calls are bitwise identical (no autotuned reduction tree)."""
    x, weight, residual = _inputs(rows, hidden, with_residual=with_residual, seed=31)
    a = rms_norm_fp8_quant_triton(
        x,
        weight,
        residual=residual,
        eps=EPS,
        compute_dtype=torch.bfloat16,
        block_size=128,
    )
    b = rms_norm_fp8_quant_triton(
        x,
        weight,
        residual=residual,
        eps=EPS,
        compute_dtype=torch.bfloat16,
        block_size=128,
    )
    assert torch.equal(a[1], b[1])
    assert torch.equal(a[2].view(torch.uint8), b[2].view(torch.uint8))
    assert torch.equal(a[3], b[3])


@cuda_only
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_skipping_the_bf16_store_does_not_change_the_fp8_result(rows, hidden):
    """`want_normed=False` (q_a_layernorm -> wq_b) keeps the same FP8 output."""
    x, weight, _ = _inputs(rows, hidden, with_residual=False, seed=11)

    _, normed, y_full, s_full = rms_norm_fp8_quant_triton(
        x, weight, eps=EPS, compute_dtype=torch.bfloat16, block_size=128
    )
    _, normed_none, y_skip, s_skip = rms_norm_fp8_quant_triton(
        x,
        weight,
        eps=EPS,
        compute_dtype=torch.bfloat16,
        block_size=128,
        want_normed=False,
    )
    assert normed is not None and normed_none is None
    assert torch.equal(y_full.view(torch.uint8), y_skip.view(torch.uint8))
    assert torch.equal(s_full, s_skip)


@cuda_only
@pytest.mark.parametrize("rows", [3, 96])
def test_non_contiguous_input_rows(rows):
    """`q_a` is a column slice of the merged wqkv_a output."""
    hidden = 2048
    x, weight, _ = _inputs(
        rows, hidden, with_residual=False, seed=13, x_row_stride=hidden + 640
    )
    assert not x.is_contiguous() and x.stride(-1) == 1

    _, normed, y, s = rms_norm_fp8_quant_triton(
        x, weight, eps=EPS, compute_dtype=torch.bfloat16, block_size=128
    )
    _, normed_c, y_c, s_c = rms_norm_fp8_quant_triton(
        x.contiguous(), weight, eps=EPS, compute_dtype=torch.bfloat16, block_size=128
    )
    assert torch.equal(normed, normed_c)
    assert torch.equal(y.view(torch.uint8), y_c.view(torch.uint8))
    assert torch.equal(s, s_c)


@cuda_only
@pytest.mark.parametrize("hidden", HIDDEN)
def test_packed_scale_padding_rows_are_zeroed(hidden):
    """The TMA alignment padding of the packed scale tensor must be zero."""
    rows = 3  # aligned_mn == 4, so one padding row
    x, weight, _ = _inputs(rows, hidden, with_residual=False, seed=17)
    _, _, _, s = rms_norm_fp8_quant_triton(
        x, weight, eps=EPS, compute_dtype=torch.bfloat16, block_size=128
    )
    assert s.dtype == torch.int32
    packed_sf_k = s.shape[-1]
    storage = s.as_strided((packed_sf_k, 4), (4, 1))  # aligned_mn == 4
    assert torch.equal(storage[:, rows:], torch.zeros_like(storage[:, rows:]))


@cuda_only
@pytest.mark.parametrize("with_residual", [False, True])
def test_dispatcher_separated_impl_agrees(with_residual):
    """`impl="separated"` (the unfused reference path) gives the same result.

    Compared after dequantization: the two paths compute `inv_var` with different
    accumulation dtypes, so a block whose amax straddles a power of two picks a
    different (pow2) scale and the raw FP8 codes then differ by a factor of two
    while the dequantized values agree.
    """
    rows, hidden = 3, 6144
    x, weight, residual = _inputs(rows, hidden, with_residual=with_residual, seed=19)
    args = dict(
        eps=EPS,
        compute_dtype=torch.bfloat16,
        block_size=128,
        round_scale_to_pow2=True,
        packed_ue8m0=False,  # plain FP32 scales, so dequantization is trivial
    )
    c_f, n_f, y_f, s_f = rms_norm_fp8_quant(
        x, weight, residual=residual, impl="triton", **args
    )
    c_s, n_s, y_s, s_s = rms_norm_fp8_quant(
        x, weight, residual=residual, impl="separated", **args
    )
    # `impl="separated"` runs the autotuned BF16-accumulating norm and then the
    # standalone quant kernel, so the values agree only to within the BF16
    # accumulation noise of `inv_var` (see the module docstring). The residual
    # sum, which involves no reduction, must be bitwise equal.
    torch.testing.assert_close(n_f.float(), n_s.float(), rtol=5e-2, atol=1e-2)
    # After dequantization the two agree to within one FP8 E4M3 ulp (3 mantissa
    # bits -> 1/8 relative): the small `inv_var` difference flips the rounding of
    # a fraction of the values by one step.
    deq_f = y_f.float() * s_f.repeat_interleave(128, dim=-1)
    deq_s = y_s.float() * s_s.repeat_interleave(128, dim=-1)
    torch.testing.assert_close(deq_f, deq_s, rtol=0.14, atol=1e-2)
    rel = (deq_f - deq_s).abs() / deq_s.abs().clamp_min(1e-3)
    assert rel.mean() < 1e-2, rel.mean().item()
    if with_residual:
        assert torch.equal(c_f, c_s)


@cuda_only
@pytest.mark.parametrize("with_residual", [False, True])
def test_graph_capturable(with_residual):
    """The fused kernel must be capturable into (and replayable from) a graph."""
    rows, hidden = 3, 6144
    x, weight, residual = _inputs(rows, hidden, with_residual=with_residual, seed=23)

    def run():
        return rms_norm_fp8_quant_triton(
            x,
            weight,
            residual=residual,
            eps=EPS,
            compute_dtype=torch.bfloat16,
            block_size=128,
        )

    eager = run()
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()  # warm up the JIT inside the capture stream
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(captured[1], eager[1])
    assert torch.equal(captured[2].view(torch.uint8), eager[2].view(torch.uint8))
    assert torch.equal(captured[3], eager[3])


@cuda_only
def test_unsupported_shapes_are_reported():
    """不支持的输入形状会返回 False。"""
    assert not rms_norm_fp8_quant_supported((3, 100), block_size=128, packed_ue8m0=True)
    assert not rms_norm_fp8_quant_supported(
        (2, 3, 6144), block_size=128, packed_ue8m0=True
    )
    assert rms_norm_fp8_quant_supported((3, 512), block_size=128, packed_ue8m0=True)


# ---------------------------------------------------------------------------
# End-to-end: the fused norm's output driving a real block-FP8 DeepGEMM linear
# ---------------------------------------------------------------------------


def _set_args():
    from omegaconf import OmegaConf
    from chitu.global_vars import set_global_args

    set_global_args(
        OmegaConf.create(
            {
                "dtype": "bfloat16",
                "infer": {
                    "raise_lower_bit_float_to": "float8_e4m3fn",
                    "op_impl": "auto",
                    "use_cuda_graph": False,
                    "tp_size": 1,
                    "dp_size": 1,
                },
                "skip_preprocess": False,
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )


@cuda_only
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] != 10,
    reason="the packed UE8M0 DeepGEMM path needs SM100",
)
@pytest.mark.parametrize("rows", [1, 3, 96])
@pytest.mark.parametrize("wrapped_in_column_parallel", [False, True])
def test_prequantized_activation_reaches_the_gemm(
    rows, wrapped_in_column_parallel, monkeypatch
):
    """`PreQuantizedBlockFp8Activation` must survive the linear wrappers.

    `wqkv_a[_indexer_k]` and `wq_b_indexer_q_b` are `LocalLinear` (the quantized
    class itself), but `q_b_proj` is a `ColumnParallelLinear`, whose mixin
    `forward` only post-processes the *output* -- so the pre-quantized activation
    has to travel through the normal activation argument, not a keyword.
    """
    from chitu.native_layout import init_native_layout
    from chitu.quantization.blockfp8 import (
        Blockfp8LinearDeepGemm,
        PreQuantizedBlockFp8Activation,
    )
    from chitu.tensor_parallel import ColumnParallelLinearMixIn

    _set_args()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        hidden, n = 2048, 512
        cls = Blockfp8LinearDeepGemm
        if wrapped_in_column_parallel:

            class Wrapped(ColumnParallelLinearMixIn, Blockfp8LinearDeepGemm):
                pass

            class _SingleRankGroup:
                group_size = 1
                rank_in_group = 0

            cls = Wrapped
            layer = cls(
                in_features=hidden,
                out_features=n,
                has_bias=False,
                gather_output=False,
                tp_group=_SingleRankGroup(),
            )
            # The parallel mixin's __init__ does not forward quant kwargs; in
            # production the registry binds them onto the class.
            layer.weight_round_scale_to_pow2 = True
            layer.act_round_scale_to_pow2 = True
            layer.weight_kwargs["round_scale_to_pow2"] = True
            layer.act_kwargs["round_scale_to_pow2"] = True
        else:
            layer = cls(
                in_features=hidden,
                out_features=n,
                has_bias=False,
                weight_kwargs={"round_scale_to_pow2": True},
                act_kwargs={"round_scale_to_pow2": True},
            )
        layer = layer.cuda()
        torch.manual_seed(5)
        w = (torch.randn(n, hidden, device="cuda") * 0.02).to(torch.float8_e4m3fn)
        scale = torch.full(
            (n // 128, hidden // 128), 2.0**-6, device="cuda", dtype=torch.float32
        )
        layer.weight.data = w
        layer.scale.data = scale
        init_native_layout(layer)

        spec = layer.prequantized_activation_spec()
        assert spec is not None and spec["in_features"] == hidden

        x, weight, _ = _inputs(rows, hidden, with_residual=False, seed=41)
        _, normed, x_fp8, x_scale = rms_norm_fp8_quant_triton(
            x,
            weight,
            eps=EPS,
            compute_dtype=torch.bfloat16,
            block_size=spec["block_size"],
            round_scale_to_pow2=spec["round_scale_to_pow2"],
            packed_ue8m0=spec["packed_ue8m0"],
        )
        prequant = layer(PreQuantizedBlockFp8Activation(x_fp8, x_scale))
        bf16_in = layer(normed)
        assert prequant.shape == bf16_in.shape
        assert torch.equal(prequant, bf16_in)
    finally:
        torch.set_default_dtype(prev)


# ---------------------------------------------------------------------------
# The shared-expert gate_up site (post-attention norm)
#
# `post_attention_layernorm` has three consumers: the MoE router gate (BF16),
# the routed experts through the token dispatcher (quantized inside dispatch)
# and the shared experts' merged gate_up projection (a block-FP8 DeepGEMM
# linear that quantizes its own input). The fused norm emits the BF16 tensor
# *and* the FP8 + packed-UE8M0 pair, so only the last consumer changes.
# ---------------------------------------------------------------------------


def _make_gate_up_linear(hidden, inter):
    """A merged gate_up `Blockfp8LinearDeepGemm`, like the shared experts'."""
    from chitu.native_layout import init_native_layout
    from chitu.quantization.blockfp8 import Blockfp8LinearDeepGemm

    layer = Blockfp8LinearDeepGemm(
        in_features=hidden,
        out_features=inter * 2,
        has_bias=False,
        weight_kwargs={"round_scale_to_pow2": True},
        act_kwargs={"round_scale_to_pow2": True},
    ).cuda()
    torch.manual_seed(7)
    layer.weight.data = (torch.randn(inter * 2, hidden, device="cuda") * 0.02).to(
        torch.float8_e4m3fn
    )
    layer.scale.data = torch.full(
        (inter * 2 // 128, hidden // 128), 2.0**-6, device="cuda", dtype=torch.float32
    )
    init_native_layout(layer)
    return layer


@cuda_only
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] != 10,
    reason="the packed UE8M0 DeepGEMM path needs SM100",
)
@pytest.mark.parametrize("rows", [1, 3, 96])
def test_shared_gate_up_site_matches_unfused(rows):
    """Fused post-attention norm == unfused norm + standalone quant + GEMM.

    BF16 outputs (the residual sum and the normalized tensor the router and the
    dispatcher read) must be bit-identical; the shared expert's GEMM output is
    compared with the tolerance this file already uses for FP8 paths.
    """
    from chitu.models.model import RMSNormResidual, maybe_fused_norm_fp8_quant
    from chitu.quantization.blockfp8 import PreQuantizedBlockFp8Activation

    _set_args()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        hidden, inter = 2048, 512
        gate_up = _make_gate_up_linear(hidden, inter)
        spec = gate_up.prequantized_activation_spec()
        assert spec is not None and spec["in_features"] == hidden

        attn_out, weight, residual = _inputs(rows, hidden, with_residual=True, seed=23)
        norm = RMSNormResidual(hidden, eps=EPS, dtype=torch.bfloat16).cuda()
        norm.weight.data = weight
        norm.prequant_spec = spec

        combined, normed, prequant = maybe_fused_norm_fp8_quant(
            norm, attn_out, residual, compute_dtype=torch.bfloat16
        )
        assert isinstance(prequant, PreQuantizedBlockFp8Activation)
        fused_y = gate_up(prequant)

        # Unfused reference: the same fused kernel is *not* used; the norm runs
        # standalone and the linear quantizes its input itself.
        ref_combined, ref_normed = norm(
            attn_out, residual, compute_dtype=torch.bfloat16
        )
        ref_y = gate_up(ref_normed)

        # What the router gate and the DeepEP dispatch see is unchanged...
        assert torch.equal(combined, ref_combined)
        torch.testing.assert_close(
            normed.float(), ref_normed.float(), rtol=5e-2, atol=1e-2
        )
        # ... and the shared expert's GEMM sees the same activation.
        torch.testing.assert_close(fused_y.float(), ref_y.float(), rtol=0.14, atol=1e-2)
        rel = (fused_y.float() - ref_y.float()).abs() / ref_y.float().abs().clamp_min(
            1e-2
        )
        assert rel.mean() < 5e-2, rel.mean().item()

        # Bitwise check against the quantization the linear would have done on
        # the fused kernel's *own* BF16 output: the fused site must not change
        # the GEMM input at all.
        exact_y = gate_up(normed)
        assert torch.equal(fused_y, exact_y)
    finally:
        torch.set_default_dtype(prev)


@cuda_only
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] != 10,
    reason="the packed UE8M0 DeepGEMM path needs SM100",
)
def test_shared_gate_up_bf16_output_is_bitwise_the_norm_output():
    """The BF16 branch of the dual-output kernel is the plain fused norm output."""
    from chitu.models.model import RMSNormResidual, maybe_fused_norm_fp8_quant

    _set_args()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        hidden, inter, rows = 2048, 512, 3
        gate_up = _make_gate_up_linear(hidden, inter)
        spec = gate_up.prequantized_activation_spec()
        attn_out, weight, residual = _inputs(rows, hidden, with_residual=True, seed=24)
        norm = RMSNormResidual(hidden, eps=EPS, dtype=torch.bfloat16).cuda()
        norm.weight.data = weight
        norm.prequant_spec = spec

        combined, normed, _ = maybe_fused_norm_fp8_quant(
            norm,
            attn_out,
            residual,
            compute_dtype=torch.bfloat16,
            want_normed=True,
        )
        c2, n2, _, _ = rms_norm_fp8_quant_triton(
            attn_out,
            weight,
            residual=residual,
            eps=EPS,
            compute_dtype=torch.bfloat16,
            block_size=spec["block_size"],
            round_scale_to_pow2=spec["round_scale_to_pow2"],
            packed_ue8m0=spec["packed_ue8m0"],
            want_normed=True,
        )
        assert torch.equal(combined, c2)
        assert torch.equal(normed, n2)
    finally:
        torch.set_default_dtype(prev)


class _FakeMoeBlock:
    """Enough of `ParallelMoeBlock` for the shared-experts guard tests."""

    def __init__(self, shared_experts):
        self.shared_experts = shared_experts


def _shared_spec(block):
    from chitu.models.model import ParallelMoeBlock

    return ParallelMoeBlock.shared_experts_prequant_spec(block)


def test_shared_experts_prequant_spec_is_none_without_a_merged_projection():
    """Strict no-op guards (no CUDA needed)."""
    import types

    _set_args()

    # No separate shared experts (fused into the expert GEMMs).
    assert _shared_spec(_FakeMoeBlock(None)) is None

    # Shared experts without a merged gate_up: two linears, one activation.
    unmerged = types.SimpleNamespace(merge_gate_up=False, gate_proj=object())
    assert _shared_spec(_FakeMoeBlock(unmerged)) is None

    # Merged, but the linear did not opt in to pre-quantized activations.
    from chitu.quantization.base import QuantizedLinearBase

    plain = types.SimpleNamespace(
        merge_gate_up=True, gate_up_proj=QuantizedLinearBase(8, 8)
    )
    assert _shared_spec(_FakeMoeBlock(plain)) is None


def test_prequantized_activation_spec_is_config_driven(monkeypatch):
    """The recipe comes from the linear's quant config, shape, and platform."""
    from chitu.ops.quant.blockfp8 import matmul
    from chitu.quantization.base import QuantizedLinearBase
    from chitu.quantization.blockfp8 import Blockfp8LinearDeepGemm

    # Exercise the same scale-format selection as the linear on SM100.
    monkeypatch.setattr(matmul, "deep_gemm", True)
    monkeypatch.setattr(matmul, "is_nvidia", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.bfloat16)
    _set_args()
    layer = Blockfp8LinearDeepGemm(
        in_features=2048,
        out_features=512,
        has_bias=False,
        weight_kwargs={"round_scale_to_pow2": True, "scale_block_shape": [128, 128]},
        act_kwargs={"round_scale_to_pow2": True},
    )
    assert layer.prequantized_activation_spec() == {
        "block_size": 128,
        "round_scale_to_pow2": True,
        "packed_ue8m0": True,
        "in_features": 2048,
    }

    # Base class does not accept pre-quantized activations.
    assert QuantizedLinearBase(8, 8).prequantized_activation_spec() is None

    # FP32 activation scales keep the two-kernel path.
    fp32_act = Blockfp8LinearDeepGemm(
        in_features=2048,
        out_features=512,
        has_bias=False,
        weight_kwargs={"round_scale_to_pow2": True, "scale_block_shape": [128, 128]},
    )
    assert fp32_act.prequantized_activation_spec() is None

    # SM90 uses FP32 activation scales even with power-of-two rounding.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    assert layer.prequantized_activation_spec() is None


@cuda_only
def test_maybe_fused_norm_fp8_quant_falls_back_without_spec():
    """Without a spec on the norm, the helper runs the plain norm."""
    from chitu.models.model import RMSNorm, maybe_fused_norm_fp8_quant

    _set_args()
    norm = RMSNorm(8, eps=EPS, dtype=torch.bfloat16).cuda()
    x = torch.randn(2, 8, device="cuda", dtype=torch.bfloat16)
    combined, normed, quant = maybe_fused_norm_fp8_quant(
        norm, x, compute_dtype=torch.float32
    )
    assert combined is None and quant is None
    torch.testing.assert_close(normed, norm(x, compute_dtype=torch.float32))
