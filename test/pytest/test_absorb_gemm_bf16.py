# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""BF16 absorb GEMM fast path and the strided ``out=`` contract.

- On Blackwell, the block-FP8 MLA absorb group GEMMs run as BF16 `torch.bmm`
  using a dequantized BF16 weight instead of the Triton block-FP8 einsum.
- The absorb GEMM can write into a strided destination (`out=`), such as a
  column slice of a wider pre-allocated q buffer.
"""

import pytest
import torch

pytest.importorskip("triton")

from omegaconf import OmegaConf

from chitu.global_vars import set_global_args
from chitu.quantization.blockfp8 import (
    Blockfp8AbsorbGemmEinsum,
    Blockfp8AbsorbGemmBmm,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _bf16_default_dtype():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    yield
    torch.set_default_dtype(old)


# GLM-5.2 MLA shapes (per attention DP rank): 64 heads, qk_nope 192, v 256,
# kv_lora 512 -> the absorb weights are [64, 512, 192] and [64, 256, 512]
# with 64x64 FP8 scale blocks.
H = 64
QK_NOPE = 192
V_HEAD = 256
KV_LORA = 512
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
                "debug": {"skip_model_load": False},
                "skip_preprocess": False,
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )


def _random_absorb_weights(n_heads, out_per_head, in_per_head, device):
    """Block-FP8 `[h, d, c]` weight + `[h, d/BLK, c/BLK]` scale."""
    w = torch.randn(n_heads, out_per_head, in_per_head, device=device) * 0.05
    blocked = w.view(n_heads, out_per_head // BLK, BLK, in_per_head // BLK, BLK)
    scale = blocked.abs().amax(dim=(2, 4)).clamp(min=1e-12).float() / 448.0
    w_fp8 = (blocked / scale[:, :, None, :, None]).to(torch.float8_e4m3fn)
    return (
        w_fp8.view(n_heads, out_per_head, in_per_head).contiguous(),
        scale.contiguous(),
    )


def _make_absorb_gemm(
    out_per_head, in_per_head, device, *, bf16_bmm=True, weight_and_scale=None
):
    _set_args()
    torch.set_default_dtype(torch.bfloat16)
    cls = Blockfp8AbsorbGemmBmm if bf16_bmm else Blockfp8AbsorbGemmEinsum
    gemm = cls(
        H,
        in_per_head,
        out_per_head,
        weight_kwargs={"scale_block_shape": [BLK, BLK]},
        act_kwargs={},
    )
    if weight_and_scale is None:
        weight_and_scale = _random_absorb_weights(H, out_per_head, in_per_head, device)
    w, s = weight_and_scale
    if bf16_bmm:
        state_dict = {"weight": w, "scale": s}
        assert gemm.try_convert_checkpoint_weight(state_dict, "weight", torch.bfloat16)
        gemm.weight.data = state_dict["weight"]
    else:
        gemm.weight.data = w
        gemm.scale.data = s
    gemm.to(device)
    return gemm


@pytest.mark.parametrize("rows", [3, 24, 96])
@pytest.mark.parametrize(
    "out_per_head, in_per_head", [(KV_LORA, QK_NOPE), (V_HEAD, KV_LORA)]
)
def test_absorb_bmm_matches_einsum(rows, out_per_head, in_per_head):
    torch.manual_seed(rows + in_per_head)
    device = "cuda"
    weight_and_scale = _random_absorb_weights(H, out_per_head, in_per_head, device)
    bmm_gemm = _make_absorb_gemm(
        out_per_head,
        in_per_head,
        device,
        bf16_bmm=True,
        weight_and_scale=weight_and_scale,
    )
    ein_gemm = _make_absorb_gemm(
        out_per_head,
        in_per_head,
        device,
        bf16_bmm=False,
        weight_and_scale=weight_and_scale,
    )

    x = torch.randn(rows, H, in_per_head, device=device, dtype=torch.bfloat16)
    assert isinstance(bmm_gemm, Blockfp8AbsorbGemmBmm)
    assert type(ein_gemm) is Blockfp8AbsorbGemmEinsum

    got = bmm_gemm(x)
    ref = ein_gemm(x)
    assert got.shape == (rows, H, out_per_head)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(
        got.float(), ref.float(), rtol=1e-2, atol=1e-2 * ref.float().abs().max().item()
    )


def test_absorb_bmm_batched_input_shape():
    """A 4D `[bs, seq, h, c]` input keeps its shape through the BMM path."""
    torch.manual_seed(0)
    device = "cuda"
    gemm = _make_absorb_gemm(KV_LORA, QK_NOPE, device)
    x = torch.randn(2, 4, H, QK_NOPE, device=device, dtype=torch.bfloat16)
    got = gemm(x)
    assert got.shape == (2, 4, H, KV_LORA)
    flat = gemm(x.reshape(8, H, QK_NOPE))
    torch.testing.assert_close(got.reshape(8, H, KV_LORA), flat)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_absorb_bmm_converts_checkpoint_weight(device):
    """checkpoint 的 block-FP8 weight + scale 会转成单个 BF16 weight。"""
    _set_args()
    torch.set_default_dtype(torch.bfloat16)
    w, s = _random_absorb_weights(H, KV_LORA, QK_NOPE, device)
    gemm = Blockfp8AbsorbGemmBmm(
        H,
        QK_NOPE,
        KV_LORA,
        weight_kwargs={"scale_block_shape": [BLK, BLK]},
        act_kwargs={},
    )
    state_dict = {"weight": w, "scale": s}
    assert gemm.try_convert_checkpoint_weight(state_dict, "weight", torch.bfloat16)
    assert "scale" not in state_dict
    assert state_dict["weight"].dtype == torch.bfloat16
    assert state_dict["weight"].shape == (H, KV_LORA, QK_NOPE)


def test_absorb_bmm_module_has_only_bf16_weight():
    """模块只注册 BF16 weight 参数，不保留 block-FP8 scale。"""
    device = "cuda"
    gemm = _make_absorb_gemm(KV_LORA, QK_NOPE, device, bf16_bmm=True)
    assert gemm.weight.dtype == torch.bfloat16
    assert not hasattr(gemm, "scale")
    assert set(dict(gemm.named_parameters())) == {"weight"}


def _fused_q_buffer(rows, device):
    return torch.empty(rows, H, KV_LORA + 64, device=device, dtype=torch.bfloat16)


@pytest.mark.parametrize("rows", [3, 24, 96])
def test_absorb_strided_out_matches_plain(rows):
    """out= 直接写入 strided buffer 时，结果与普通输出逐位一致。"""
    torch.manual_seed(rows)
    device = "cuda"
    gemm = _make_absorb_gemm(KV_LORA, QK_NOPE, device)
    x = torch.randn(rows, H, QK_NOPE, device=device, dtype=torch.bfloat16)

    assert gemm.supports_strided_out()
    buf = _fused_q_buffer(rows, device)
    out = gemm(x, out=buf[..., :KV_LORA])
    assert out.data_ptr() == buf.data_ptr()
    assert out.stride() == (H * (KV_LORA + 64), KV_LORA + 64, 1)
    # Bit-exact: same kernel, only a different output stride.
    torch.testing.assert_close(out, gemm(x), rtol=0, atol=0)
