# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

# Class-level behaviors of the blockfp8 MoE experts implementations. Their
# numerical coverage lives in the distributed test
# (test/dist_pytest/test_parallel_moe_block.py), which runs the classes inside a
# real ParallelMoeBlock; this file holds the checks that need no distributed
# environment.

import pytest
import torch
from omegaconf import OmegaConf

from chitu.global_vars import set_global_args
from chitu.quantization import Blockfp8MoeExpertsUnmergedWeightOnly


def test_blockfp8_moe_experts_weight_only_rejects_prequantized_input():
    """The weight-only classes compute on bf16 activations.

    Pre-quantized inputs (what the dispatch fusion produces for the FP8-compute
    selection) must be rejected rather than silently misinterpreted.
    """
    set_global_args(
        OmegaConf.create(
            {
                "infer": {
                    "op_impl": "torch",
                    "raise_lower_bit_float_to": "bfloat16",
                },
                "models": {
                    "backend_config": {"rules": []},
                    "weight_act_quant": {"rules": []},
                },
            }
        ),
        need_ensure=False,
        need_preprocess=False,
    )
    with torch.device("meta"):
        module = Blockfp8MoeExpertsUnmergedWeightOnly(
            dim=64,
            moe_inter_dim=32,
            global_n_experts=1,
            experts_start_idx=0,
            experts_end_idx=1,
            n_activated_experts=1,
            checkpoint_prefix="experts",
        )
    x = torch.zeros(2, 64, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="pre-quantized"):
        module.forward_ith_expert_gate(0, x, torch.ones(1))
