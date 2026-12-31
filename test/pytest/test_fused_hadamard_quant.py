# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Fused Hadamard transform + block-FP8 activation quantization for the DSA indexer.

- ``hadamard_blockfp8_act_quant`` fuses the transform and the quantization into
  one Triton kernel, with the ``weights`` constants folded into Q's scale.
- Triton can fuse a pending ``hadamard_transform`` into ``blockfp8_act_quant``
  when the input and the requested scale layout are supported.
"""

from unittest.mock import patch

import pytest
import torch

pytest.importorskip("triton")

from chitu.lazy import eval_lazy
from chitu.ops import blockfp8_act_quant, hadamard_transform

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

INDEX_HEADS = 32
INDEX_HEAD_DIM = 128


# ---------------------------------------------------------------------------
# fused indexer hadamard + block-FP8 quant
# ---------------------------------------------------------------------------


def _fused_indexer_ops():
    try:
        from chitu.ops.triton_ops import (
            hadamard_blockfp8_act_quant,
            hadamard_blockfp8_act_quant_supported,
        )
    except Exception as e:  # pragma: no cover
        pytest.skip(f"fused indexer prep unavailable: {e}")
    return hadamard_blockfp8_act_quant, hadamard_blockfp8_act_quant_supported


def _unfused_indexer_prep(x):
    rotated = eval_lazy(hadamard_transform(x, scale=x.shape[-1] ** -0.5))
    return blockfp8_act_quant(rotated, scale_block_size=INDEX_HEAD_DIM)


@pytest.mark.parametrize(
    "shape",
    [
        (3, INDEX_HEAD_DIM),
        (3, INDEX_HEADS, INDEX_HEAD_DIM),
        (96, INDEX_HEADS, INDEX_HEAD_DIM),
    ],
)
def test_fused_hadamard_quant_matches_unfused(shape):
    """融合的 Hadamard+FP8 quant 与未融合路径在容差内一致。"""
    fused, supported = _fused_indexer_ops()
    torch.manual_seed(len(shape) * 100 + shape[0])
    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    assert supported(x, block_size=INDEX_HEAD_DIM)

    ref_y, ref_s = _unfused_indexer_prep(x)
    got_y, got_s = fused(
        x, hadamard_scale=INDEX_HEAD_DIM**-0.5, block_size=INDEX_HEAD_DIM
    )

    assert got_y.shape == ref_y.shape and got_y.dtype == ref_y.dtype
    assert got_s.shape == ref_s.shape and got_s.dtype == ref_s.dtype
    torch.testing.assert_close(got_s, ref_s, rtol=1e-2, atol=0)

    # An exact FP32 hadamard, to score both paths against. The unfused path
    # rounds the transform to BF16 before quantizing; the fused kernel keeps
    # FP32 all the way into the FP8 rounding, so the two can land on adjacent
    # FP8 codes (a full e4m3 step is ~12% relative). Require the fused result to
    # be within one FP8 rounding of exact, and no worse than the unfused one.
    from chitu.ops.triton_ops.quant.blockfp8.hadamard_quant import _hadamard_matrix

    h = _hadamard_matrix(INDEX_HEAD_DIM, torch.float32, x.device)
    exact = (x.float().reshape(-1, INDEX_HEAD_DIM) @ h).reshape(x.shape) * (
        INDEX_HEAD_DIM**-0.5
    )
    got = got_y.float() * got_s
    ref = ref_y.float() * ref_s
    scale = exact.abs().amax().item()
    torch.testing.assert_close(got, exact, rtol=7e-2, atol=1e-4 * scale)
    assert (got - exact).abs().max().item() <= (ref - exact).abs().max().item() * 1.05


def test_fused_hadamard_quant_scale_mul():
    """`scale_mul` folds the `weights` constants into Q's scale exactly."""
    fused, _ = _fused_indexer_ops()
    torch.manual_seed(3)
    x = torch.randn(3, INDEX_HEADS, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    const = INDEX_HEADS**-0.5 * INDEX_HEAD_DIM**-0.5
    y0, s0 = fused(x, hadamard_scale=INDEX_HEAD_DIM**-0.5, block_size=INDEX_HEAD_DIM)
    y1, s1 = fused(
        x,
        hadamard_scale=INDEX_HEAD_DIM**-0.5,
        block_size=INDEX_HEAD_DIM,
        scale_mul=const,
    )
    torch.testing.assert_close(y1, y0, rtol=0, atol=0)
    torch.testing.assert_close(s1, s0 * const, rtol=0, atol=0)


def test_fused_indexer_weights_matches_unfused():
    """The whole `weights` chain, fused-scale form vs the original three muls."""
    fused, _ = _fused_indexer_ops()
    torch.manual_seed(17)
    rows = 3
    softmax_scale = INDEX_HEAD_DIM**-0.5
    const = INDEX_HEADS**-0.5 * softmax_scale
    q_rot = torch.randn(
        rows, INDEX_HEADS, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    proj = torch.randn(rows, INDEX_HEADS, device="cuda", dtype=torch.bfloat16)

    _, ref_scale = _unfused_indexer_prep(q_rot)
    ref = (proj * INDEX_HEADS**-0.5).unsqueeze(-1) * ref_scale * softmax_scale

    _, got_scale = fused(
        q_rot,
        hadamard_scale=INDEX_HEAD_DIM**-0.5,
        block_size=INDEX_HEAD_DIM,
        scale_mul=const,
    )
    got = proj.unsqueeze(-1) * got_scale

    assert got.dtype == torch.float32 and got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item())


def test_fused_hadamard_quant_strided_input():
    """The indexer's Q is a column slice of the merged q_b projection output."""
    fused, supported = _fused_indexer_ops()
    torch.manual_seed(29)
    rows = 3
    wide = torch.randn(
        rows, INDEX_HEADS * INDEX_HEAD_DIM + 4096, device="cuda", dtype=torch.bfloat16
    )
    strided = wide[:, : INDEX_HEADS * INDEX_HEAD_DIM].view(
        rows, INDEX_HEADS, INDEX_HEAD_DIM
    )
    assert not strided.is_contiguous()
    assert supported(strided, block_size=INDEX_HEAD_DIM)

    got_y, got_s = fused(
        strided, hadamard_scale=INDEX_HEAD_DIM**-0.5, block_size=INDEX_HEAD_DIM
    )
    ref_y, ref_s = fused(
        strided.contiguous(),
        hadamard_scale=INDEX_HEAD_DIM**-0.5,
        block_size=INDEX_HEAD_DIM,
    )
    torch.testing.assert_close(got_y.float(), ref_y.float(), rtol=0, atol=0)
    torch.testing.assert_close(got_s, ref_s, rtol=0, atol=0)


def test_fused_hadamard_quant_unsupported_shapes():
    """不支持的形状、dtype 和 stride 会返回 False。"""
    _, supported = _fused_indexer_ops()
    x = torch.randn(4, 96, device="cuda", dtype=torch.bfloat16)
    assert not supported(x, block_size=INDEX_HEAD_DIM)  # last dim != block_size
    assert not supported(x.float(), block_size=96)  # fp32 input
    # The last dimension must be dense.
    x2 = torch.randn(4, 4, INDEX_HEAD_DIM, 2, device="cuda", dtype=torch.bfloat16)
    assert not supported(x2[..., 0], block_size=INDEX_HEAD_DIM)  # stride(-1) == 2
    # Only 2D/3D inputs are addressed by the kernel.
    x3 = torch.randn(2, 2, 4, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    assert not supported(x3, block_size=INDEX_HEAD_DIM)


# ---------------------------------------------------------------------------
# lazy Hadamard + block-FP8 quant dispatch
# ---------------------------------------------------------------------------


@pytest.fixture
def fused_kernel():
    from chitu.ops.triton_ops.quant.blockfp8 import convert

    with patch.object(
        convert,
        "hadamard_blockfp8_act_quant",
        wraps=convert.hadamard_blockfp8_act_quant,
    ) as kernel:
        yield kernel


@pytest.mark.parametrize("impl", ["auto", "triton"])
def test_blockfp8_act_quant_fuses_lazy_hadamard(impl, fused_kernel):
    """Triton consumes the original input without materializing the transform."""
    fused, supported = _fused_indexer_ops()
    torch.manual_seed(41)
    x = torch.randn(3, INDEX_HEADS, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    assert supported(x, block_size=INDEX_HEAD_DIM)

    lazy = hadamard_transform(x, scale=INDEX_HEAD_DIM**-0.5)
    got_y, got_s = blockfp8_act_quant(lazy, scale_block_size=INDEX_HEAD_DIM, impl=impl)
    fused_kernel.assert_called_once()
    assert not lazy.is_evaluated()
    ref_y, ref_s = fused(
        x, hadamard_scale=INDEX_HEAD_DIM**-0.5, block_size=INDEX_HEAD_DIM
    )
    assert got_y.shape == ref_y.shape and got_y.dtype == ref_y.dtype
    assert got_s.shape == ref_s.shape and got_s.dtype == ref_s.dtype
    torch.testing.assert_close(got_y.float(), ref_y.float(), rtol=0, atol=0)
    torch.testing.assert_close(got_s, ref_s, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case", ["partial_block", "packed_ue8m0", "explicit_impl", "view", "evaluated"]
)
def test_blockfp8_act_quant_hadamard_fallback(case, fused_kernel):
    """Honor the requested transform, view and quantization layout on fallback."""
    x = torch.randn(3, INDEX_HEADS, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    lazy = hadamard_transform(
        x,
        scale=INDEX_HEAD_DIM**-0.5,
        impl="torch" if case == "explicit_impl" else "auto",
    )
    if case == "view":
        lazy = lazy.view(-1, INDEX_HEAD_DIM)
    elif case == "evaluated":
        eval_lazy(lazy)

    kwargs = dict(
        scale_block_size=64 if case == "partial_block" else INDEX_HEAD_DIM,
        packed_ue8m0=case == "packed_ue8m0",
        round_scale_to_pow2=case == "packed_ue8m0",
        impl="triton",
    )
    got_y, got_s = blockfp8_act_quant(lazy, **kwargs)
    fused_kernel.assert_not_called()
    assert lazy.is_evaluated()
    ref_y, ref_s = blockfp8_act_quant(eval_lazy(lazy), **kwargs)
    torch.testing.assert_close(got_y.float(), ref_y.float(), rtol=0, atol=0)
    torch.testing.assert_close(got_s, ref_s, rtol=0, atol=0)
