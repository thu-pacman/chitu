# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Merged q_nope/q_pe buffer and RoPE-to-external-buffer.

The absorb-1 GEMM and the q RoPE write into one preallocated
`[rows, h, kv_lora_rank + qk_rope_head_dim]` buffer, so the FlashMLA backend
gets the contiguous query it wants without a per-layer `torch.cat`.
"""

import pytest
import torch

pytest.importorskip("triton")

from omegaconf import OmegaConf

from chitu.attn_backend.flash_mla_backend import merged_q_nope_pe_view
from chitu.batched_freqs_cis import BatchedFreqsCis
from chitu.global_vars import set_global_args
from chitu.ops import apply_rotary_pos_emb_partial
from chitu.quantization.blockfp8 import Blockfp8AbsorbGemmBmm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _bf16_default_dtype():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    yield
    torch.set_default_dtype(old)


H = 64
QK_NOPE = 192
V_HEAD = 256
KV_LORA = 512
QK_ROPE = 64
BLK = 64


def _set_args():
    infer = {
        "raise_lower_bit_float_to": "float8_e4m3fn",
        "op_impl": "auto",
        "use_cuda_graph": False,
        "tp_size": 1,
        "dp_size": 1,
    }
    set_global_args(
        OmegaConf.create(
            {
                "infer": infer,
                "skip_preprocess": False,
                "use_float32_rotary": False,
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )


def _random_absorb_weights(n_heads, out_per_head, in_per_head, device):
    w = torch.randn(n_heads, out_per_head, in_per_head, device=device) * 0.05
    blocked = w.view(n_heads, out_per_head // BLK, BLK, in_per_head // BLK, BLK)
    scale = blocked.abs().amax(dim=(2, 4)).clamp(min=1e-12).float() / 448.0
    w_fp8 = (blocked / scale[:, :, None, :, None]).to(torch.float8_e4m3fn)
    return (
        w_fp8.view(n_heads, out_per_head, in_per_head).contiguous(),
        scale.contiguous(),
    )


def _make_absorb_gemm(out_per_head, in_per_head, device):
    _set_args()
    torch.set_default_dtype(torch.bfloat16)
    gemm = Blockfp8AbsorbGemmBmm(
        H,
        in_per_head,
        out_per_head,
        weight_kwargs={"scale_block_shape": [BLK, BLK]},
        act_kwargs={},
    )
    w, s = _random_absorb_weights(H, out_per_head, in_per_head, device)
    state_dict = {"weight": w, "scale": s}
    assert gemm.try_convert_checkpoint_weight(state_dict, "weight", torch.bfloat16)
    gemm.weight.data = state_dict["weight"]
    gemm.to(device)
    return gemm


def _fused_q_buffer(rows, device):
    return torch.empty(rows, H, KV_LORA + QK_ROPE, device=device, dtype=torch.bfloat16)


@pytest.mark.parametrize("rows", [3, 24])
def test_merged_q_view_matches_cat(rows):
    """同一 buffer 中相邻的 q_nope/q_pe 可以零拷贝合并，其余情况返回 None。"""
    torch.manual_seed(rows)
    device = "cuda"
    buf = _fused_q_buffer(rows, device)
    buf.normal_()
    q_nope = buf[..., :KV_LORA]
    q_pe = buf[..., KV_LORA:]

    merged = merged_q_nope_pe_view(q_nope, q_pe)
    assert merged is not None
    assert merged.data_ptr() == buf.data_ptr()
    assert merged.shape == (rows, H, KV_LORA + QK_ROPE)
    torch.testing.assert_close(
        merged, torch.cat([q_nope, q_pe], dim=-1), rtol=0, atol=0
    )

    # Separately allocated tensors must fall back to the cat.
    assert merged_q_nope_pe_view(q_nope.contiguous(), q_pe.contiguous()) is None
    # A gap between the two column ranges must also fall back.
    wide = torch.empty(
        rows, H, KV_LORA + QK_ROPE + 8, device=device, dtype=torch.bfloat16
    )
    assert merged_q_nope_pe_view(wide[..., :KV_LORA], wide[..., KV_LORA:-8]) is None


@pytest.mark.parametrize("rows", [3, 24])
def test_rotary_partial_writes_strided_q_out(rows):
    """`q_rotary_out` puts the RoPE'd q_pe in the fused buffer, bit-exactly."""
    _set_args()
    torch.manual_seed(rows + 7)
    device = "cuda"
    q = torch.randn(rows, H, QK_NOPE + QK_ROPE, device=device, dtype=torch.bfloat16)
    kv = torch.randn(rows, 1, KV_LORA + QK_ROPE, device=device, dtype=torch.bfloat16)
    cos = torch.randn(rows, QK_ROPE // 2, device=device, dtype=torch.bfloat16)
    sin = torch.randn(rows, QK_ROPE // 2, device=device, dtype=torch.bfloat16)
    freqs_cis = BatchedFreqsCis(cos, sin)

    _, _, ref_nope, ref_pe, _, _, _, _ = apply_rotary_pos_emb_partial(
        q.clone(),
        kv.clone(),
        freqs_cis,
        q_rotary_begin=QK_NOPE,
        k_rotary_begin=KV_LORA,
        rotary_type="interleaved",
    )

    buf = _fused_q_buffer(rows, device)
    _, _, got_nope, got_pe, _, _, _, _ = apply_rotary_pos_emb_partial(
        q.clone(),
        kv.clone(),
        freqs_cis,
        q_rotary_begin=QK_NOPE,
        k_rotary_begin=KV_LORA,
        rotary_type="interleaved",
        q_rotary_out=buf[..., KV_LORA:],
    )
    assert got_pe.data_ptr() == buf[..., KV_LORA:].data_ptr()
    torch.testing.assert_close(got_pe, ref_pe, rtol=0, atol=0)
    torch.testing.assert_close(got_nope, ref_nope, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [3, 24])
def test_fused_q_buffer_end_to_end(rows):
    """absorb-1 + RoPE into one buffer == einsum + rope + torch.cat."""
    torch.manual_seed(rows + 11)
    device = "cuda"
    gemm = _make_absorb_gemm(KV_LORA, QK_NOPE, device)
    q = torch.randn(rows, H, QK_NOPE + QK_ROPE, device=device, dtype=torch.bfloat16)
    kv = torch.randn(rows, 1, KV_LORA + QK_ROPE, device=device, dtype=torch.bfloat16)
    cos = torch.randn(rows, QK_ROPE // 2, device=device, dtype=torch.bfloat16)
    sin = torch.randn(rows, QK_ROPE // 2, device=device, dtype=torch.bfloat16)
    freqs_cis = BatchedFreqsCis(cos, sin)

    _, _, ref_nope, ref_pe, _, _, _, _ = apply_rotary_pos_emb_partial(
        q.clone(),
        kv.clone(),
        freqs_cis,
        q_rotary_begin=QK_NOPE,
        k_rotary_begin=KV_LORA,
        rotary_type="interleaved",
    )
    ref = torch.cat([gemm(ref_nope), ref_pe], dim=-1)

    buf = _fused_q_buffer(rows, device)
    _, _, got_nope, got_pe, _, _, _, _ = apply_rotary_pos_emb_partial(
        q.clone(),
        kv.clone(),
        freqs_cis,
        q_rotary_begin=QK_NOPE,
        k_rotary_begin=KV_LORA,
        rotary_type="interleaved",
        q_rotary_out=buf[..., KV_LORA:],
    )
    gemm(got_nope, out=buf[..., :KV_LORA])
    merged = merged_q_nope_pe_view(buf[..., :KV_LORA], buf[..., KV_LORA:])
    assert merged is not None
    torch.testing.assert_close(merged, ref, rtol=0, atol=0)
