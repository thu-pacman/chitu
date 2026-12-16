# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from omegaconf import OmegaConf

from chitu.device_type import is_nvidia
from chitu.global_vars import set_global_args
from chitu.lazy import eval_lazy
from chitu.moe.batched_routed_activation import IndexedBatchedRoutedActivation
from chitu.native_layout import init_native_layout
from chitu.optdep import triton
from chitu.ops.quant.blockfp4.convert import (
    blockfp4_weight_dequant,
    fp4_fake_quant,
    pack_every_two_fp4_e2m1_in_uint8_to_one_uint8,
    to_fp4_e2m1_in_uint8,
)
from chitu.quantization.blockfp4 import (
    Blockfp4MoeExpertsPackKStride64,
    Blockfp4MoeExpertsPackKStride64WeightOnly,
)
from chitu.testing import assert_close


def _quantize_blockfp4_weight(weight: torch.Tensor):
    """
    Quantize a 2-D [out_features, in_features] weight into the blockfp4 checkpoint
    format: the packed fp4 payload [out_features, in_features // 2], the e4m3 block
    scales [out_features, in_features // 16] (uint8 bits), and the fp32 global scale.
    """
    fake_quantized, block_scale, global_scale = fp4_fake_quant(
        weight, block_size=16, quant=True
    )
    # `fake_quantized` holds exact fp4 level values, so the nibble encoding is exact.
    nibbles = to_fp4_e2m1_in_uint8(fake_quantized)
    packed = pack_every_two_fp4_e2m1_in_uint8_to_one_uint8(nibbles)
    return packed, block_scale.view(torch.uint8), global_scale


class _Blockfp4MoeFixture:
    """
    Synthetic blockfp4 (nvfp4) MoE experts weights plus a dequantized reference.

    The checkpoint-format tensors follow the merged gate/up layout: the payload and
    block scales concatenate gate rows then up rows, and `weight_scale_2` carries one
    global scale for gate and another for up.
    """

    def __init__(self, *, n_experts, dim, moe_inter_dim, topk, batch_size, seed):
        torch.manual_seed(seed)
        self.n_experts = n_experts
        self.dim = dim
        self.moe_inter_dim = moe_inter_dim
        self.topk = topk

        gate = torch.randn(
            n_experts, moe_inter_dim, dim, dtype=torch.bfloat16, device="cuda"
        )
        up = torch.randn(
            n_experts, moe_inter_dim, dim, dtype=torch.bfloat16, device="cuda"
        )
        down = torch.randn(
            n_experts, dim, moe_inter_dim, dtype=torch.bfloat16, device="cuda"
        )

        gate_payload, gate_scale, gate_global = self._quantize_each_expert(gate)
        up_payload, up_scale, up_global = self._quantize_each_expert(up)
        down_payload, down_scale, down_global = self._quantize_each_expert(down)

        self.state_dict = {
            "gate_up_proj_weight": torch.cat([gate_payload, up_payload], dim=1),
            "gate_up_proj_weight_scale": torch.cat([gate_scale, up_scale], dim=1),
            "gate_up_proj_weight_scale_2": torch.stack(
                [gate_global, up_global], dim=1
            ).reshape(n_experts, 2, 1),
            "gate_up_proj_input_scale": torch.ones(
                n_experts, 2, 1, dtype=torch.float32, device="cuda"
            ),
            "down_proj_weight": down_payload,
            "down_proj_weight_scale": down_scale,
            "down_proj_weight_scale_2": down_global.reshape(n_experts, 1, 1),
            "down_proj_input_scale": torch.ones(
                n_experts, 1, 1, dtype=torch.float32, device="cuda"
            ),
        }

        # The fp32 reference the quantized computations are compared against.
        self.gate_ref = self._dequantize_each_expert(
            gate_payload, gate_scale, gate_global
        )
        self.up_ref = self._dequantize_each_expert(up_payload, up_scale, up_global)
        self.down_ref = self._dequantize_each_expert(
            down_payload, down_scale, down_global
        )

        self.x = torch.randn(batch_size, dim, dtype=torch.bfloat16, device="cuda")
        self.token_to_expert_indices = torch.randint(
            0, n_experts, (batch_size, topk), dtype=torch.int64, device="cuda"
        )
        topk_weights = torch.rand(batch_size, topk, dtype=torch.float32, device="cuda")
        self.topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    @staticmethod
    def _quantize_each_expert(weight: torch.Tensor):
        payloads, scales, globals_ = zip(
            *(_quantize_blockfp4_weight(weight[i]) for i in range(weight.shape[0]))
        )
        return torch.stack(payloads), torch.stack(scales), torch.stack(globals_)

    @staticmethod
    def _dequantize_each_expert(payload: torch.Tensor, scale: torch.Tensor, global_):
        return torch.stack(
            [
                blockfp4_weight_dequant(
                    payload[i], scale[i].view(torch.float8_e4m3fn), global_[i], 16
                )
                for i in range(payload.shape[0])
            ]
        )

    def routed_x(self) -> IndexedBatchedRoutedActivation:
        return IndexedBatchedRoutedActivation(
            activation=self.x,
            token_to_expert_indices=self.token_to_expert_indices,
            expected_n_tokens_per_expert=self.x.shape[0],
            expert_ids_are_local=False,
        )

    def reference_forward(self) -> torch.Tensor:
        x = self.x.float()
        ref = torch.zeros(x.shape[0], self.dim, dtype=torch.float32, device="cuda")
        for t in range(x.shape[0]):
            for k in range(self.topk):
                expert = int(self.token_to_expert_indices[t, k])
                gate = x[t] @ self.gate_ref[expert].T
                up = x[t] @ self.up_ref[expert].T
                intermediate = torch.nn.functional.silu(gate) * up
                ref[t] += self.topk_weights[t, k] * (
                    intermediate @ self.down_ref[expert].T
                )
        return ref

    def reference_ith_expert_gate_up(self, i: int) -> torch.Tensor:
        x = self.x.float()
        return torch.cat([x @ self.gate_ref[i].T, x @ self.up_ref[i].T], dim=-1)


def _build_experts(cls, fixture: _Blockfp4MoeFixture):
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        module = cls(
            dim=fixture.dim,
            moe_inter_dim=fixture.moe_inter_dim,
            global_n_experts=fixture.n_experts,
            experts_start_idx=0,
            experts_end_idx=fixture.n_experts,
            n_activated_experts=fixture.topk,
            checkpoint_prefix="experts",
        )
    init_native_layout(module)
    module.load_state_dict(fixture.state_dict, strict=True, assign=True)
    return module


# Each class runs with the `infer.raise_lower_bit_float_to` value its registration
# guard selects it under: the hard class under FP8 compute, the weight-only class under
# bf16 compute. The classes themselves no longer branch on this config.
#
# Both classes are registered for NVIDIA platforms only (`is_nvidia()` guards), and
# their triton kernels are only validated there - other triton forks cannot
# necessarily compile them (the metax compiler aborts on the fused-experts kernel).
@pytest.mark.parametrize(
    "cls,raise_to",
    [
        (Blockfp4MoeExpertsPackKStride64, "float8_e4m3fn"),
        (Blockfp4MoeExpertsPackKStride64WeightOnly, "bfloat16"),
    ],
)
@pytest.mark.skipif(
    not is_nvidia(), reason="pins the NVIDIA-platform blockfp4 MoE classes"
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="This test requires a GPU")
@pytest.mark.skipif(not triton, reason="triton is not available")
def test_blockfp4_moe_experts_forward_matches_dequantized_reference(cls, raise_to):
    set_global_args(
        OmegaConf.create(
            {
                "infer": {"raise_lower_bit_float_to": raise_to, "op_impl": "auto"},
                "debug": {"disable_inter_op_auto_tune": True},
                "skip_preprocess": False,
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )

    fixture = _Blockfp4MoeFixture(
        n_experts=4,
        dim=256,
        moe_inter_dim=128,
        topk=2,
        batch_size=8,
        seed=0,
    )
    module = _build_experts(cls, fixture)

    output = eval_lazy(module.forward(fixture.routed_x(), fixture.topk_weights))
    # The hard class additionally quantizes activations to blockfp8, so its output
    # carries the activation quantization error on top of the fp4 weight error.
    cos_sim_tol = 0.02 if cls is Blockfp4MoeExpertsPackKStride64 else 0.01
    assert_close(output.float(), fixture.reference_forward(), cos_sim_tol=cos_sim_tol)


@pytest.mark.parametrize(
    "cls,raise_to",
    [
        (Blockfp4MoeExpertsPackKStride64, "float8_e4m3fn"),
        (Blockfp4MoeExpertsPackKStride64WeightOnly, "bfloat16"),
    ],
)
@pytest.mark.skipif(
    not is_nvidia(), reason="pins the NVIDIA-platform blockfp4 MoE classes"
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="This test requires a GPU")
@pytest.mark.skipif(not triton, reason="triton is not available")
def test_blockfp4_moe_experts_per_expert_gate_up_matches_dequantized_reference(
    cls,
    raise_to,
):
    set_global_args(
        OmegaConf.create(
            {
                "infer": {"raise_lower_bit_float_to": raise_to, "op_impl": "auto"},
                "debug": {"disable_inter_op_auto_tune": True},
                "skip_preprocess": False,
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )

    fixture = _Blockfp4MoeFixture(
        n_experts=4,
        dim=256,
        moe_inter_dim=128,
        topk=2,
        batch_size=8,
        seed=1,
    )
    module = _build_experts(cls, fixture)

    gate_up = module.forward_ith_expert_gate_up(0, fixture.x)
    cos_sim_tol = 0.02 if cls is Blockfp4MoeExpertsPackKStride64 else 0.01
    assert_close(
        gate_up.float(),
        fixture.reference_ith_expert_gate_up(0),
        cos_sim_tol=cos_sim_tol,
    )
