# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from chitu.global_vars import set_global_args
from chitu.models.model import Transformer
from chitu.models.model_hf_qwen3_next import TransformerHFQwen3Next
from chitu.quantization.llmint8 import LLMInt8Linear


def _make_args():
    args = OmegaConf.create(
        {
            "models": {
                "weight_act_quant": {
                    "rules": [
                        {
                            "regex": ".*",
                            "weight_type": "llmint8",
                            "act_type": "llmint8",
                            "weight_kwargs": {
                                "has_fp16_weights": False,
                                "threshold": 6.0,
                            },
                        }
                    ]
                },
                "backend_config": {"rules": []},
            },
            "infer": {
                "fuse_shared_experts": False,
                "process_group_timeout_seconds": None,
            },
            "keep_dtype_in_checkpoint": False,
        }
    )
    set_global_args(args, need_ensure=False, need_preprocess=False)
    return args


def test_only_quantize_llmint8_modules():
    pytest.importorskip("bitsandbytes")
    model = torch.nn.Module()
    model.params = _make_args().models
    model.pos_embed = torch.nn.Embedding(16, 32)
    model.proj = LLMInt8Linear(4, 8, False)
    checkpoint = {
        "pos_embed.weight": torch.randn(16, 32),
        "proj.weight": torch.randn(8, 4),
    }
    Transformer._prepare_llmint8_weights(model, checkpoint)
    assert checkpoint["pos_embed.weight"].dtype == torch.float32
    assert "pos_embed.SCB" not in checkpoint
    assert checkpoint["proj.weight"].dtype == torch.int8
    assert checkpoint["proj.SCB"].shape == (8,)


def test_llmint8_split_and_merge_tensors_roundtrip():
    rules = _make_args().models.weight_act_quant.rules

    class _DummyModel(Transformer):
        def __init__(self, params):
            torch.nn.Module.__init__(self)
            self.params = params

    model = _DummyModel(SimpleNamespace(weight_act_quant=SimpleNamespace(rules=rules)))
    weight = torch.arange(12 * 8, dtype=torch.int8).view(12, 8)
    scb = torch.arange(12, dtype=torch.float32)
    state_dict = {
        "layers.0.self_attn.qkv_proj.weight": weight,
        "layers.0.self_attn.qkv_proj.SCB": scb,
    }

    Transformer.process_state_dict_for_splitting_tensors(
        model,
        state_dict,
        "qkv_proj",
        tgt_layer_to_proportion=OrderedDict(
            [("q_proj", 2), ("k_proj", 1), ("v_proj", 1)]
        ),
    )

    assert state_dict["layers.0.self_attn.q_proj.weight"].shape == (6, 8)
    assert state_dict["layers.0.self_attn.k_proj.weight"].shape == (3, 8)
    assert state_dict["layers.0.self_attn.v_proj.weight"].shape == (3, 8)
    assert state_dict["layers.0.self_attn.q_proj.SCB"].shape == (6,)
    assert state_dict["layers.0.self_attn.k_proj.SCB"].shape == (3,)
    assert state_dict["layers.0.self_attn.v_proj.SCB"].shape == (3,)

    Transformer.process_state_dict_for_merging_tensors(
        model,
        state_dict,
        "qkv_proj",
        ["q_proj", "k_proj", "v_proj"],
    )

    assert torch.equal(state_dict["layers.0.self_attn.qkv_proj.weight"], weight)
    assert torch.equal(state_dict["layers.0.self_attn.qkv_proj.SCB"], scb)


def test_qwen_q_gate_split_splits_prequantized_scb():
    rules = _make_args().models.weight_act_quant.rules
    dummy = SimpleNamespace(
        params=SimpleNamespace(
            n_heads=4,
            head_dim=2,
            weight_act_quant=SimpleNamespace(rules=rules),
        )
    )
    weight = torch.arange(16 * 4, dtype=torch.int8).view(16, 4)
    scb = torch.arange(16, dtype=torch.float32)
    state_dict = {
        "layers.0.self_attn.q_proj.weight": weight,
        "layers.0.self_attn.q_proj.SCB": scb,
    }

    TransformerHFQwen3Next.process_state_dict_for_splitting_q_gate(dummy, state_dict)

    q_weight, gate_weight = weight.view(4, 4, 4).chunk(2, dim=1)
    q_scb, gate_scb = scb.view(4, 4).chunk(2, dim=1)
    assert torch.equal(
        state_dict["layers.0.self_attn.q_proj.weight"], q_weight.reshape(8, 4)
    )
    assert torch.equal(
        state_dict["layers.0.self_attn.attn_gate.weight"], gate_weight.reshape(8, 4)
    )
    assert torch.equal(state_dict["layers.0.self_attn.q_proj.SCB"], q_scb.reshape(8))
    assert torch.equal(
        state_dict["layers.0.self_attn.attn_gate.SCB"], gate_scb.reshape(8)
    )


def test_qwen_in_proj_split_splits_prequantized_scb():
    rules = _make_args().models.weight_act_quant.rules

    class _DummyQwen(TransformerHFQwen3Next):
        def __init__(self, params):
            torch.nn.Module.__init__(self)
            self.params = params

    dummy = _DummyQwen(
        SimpleNamespace(
            n_heads=4,
            n_kv_heads=4,
            linear_n_qk_heads=2,
            linear_n_v_heads=1,
            weight_act_quant=SimpleNamespace(rules=rules),
        )
    )
    weight = torch.arange(12 * 4, dtype=torch.int8).view(12, 4)
    scb = torch.arange(12, dtype=torch.float32)
    state_dict = {
        "layers.0.linear_attn.in_proj_qkvz.weight": weight,
        "layers.0.linear_attn.in_proj_qkvz.SCB": scb,
    }

    dummy.process_state_dict_for_splitting_qkv(state_dict)

    expected_rows = {"in_proj_q": 4, "in_proj_k": 4, "in_proj_v": 2, "in_proj_z": 2}
    for layer, rows in expected_rows.items():
        assert state_dict[f"layers.0.linear_attn.{layer}.weight"].shape == (rows, 4)
        assert state_dict[f"layers.0.linear_attn.{layer}.SCB"].shape == (rows,)
    assert "layers.0.linear_attn.in_proj_qkvz.weight" not in state_dict
    assert "layers.0.linear_attn.in_proj_qkvz.SCB" not in state_dict


@pytest.mark.parametrize("layout,scale_size", [(1, 4), (0, 3)])
def test_invalid_prequantized_checkpoint(layout, scale_size):
    pytest.importorskip("bitsandbytes")
    layer = LLMInt8Linear(8, 4, False)
    checkpoint = {
        "weight": torch.zeros(4, 8, dtype=torch.int8),
        "SCB": torch.ones(scale_size),
        "weight_format": torch.tensor(layout),
    }
    with pytest.raises(ValueError, match="row-major|scale per output"):
        layer.load_state_dict(checkpoint)


@torch.inference_mode()
def test_kept_fp16_weights_follow_updates():
    pytest.importorskip("bitsandbytes")
    layer = LLMInt8Linear(4, 4, False, weight_kwargs={"has_fp16_weights": True})
    layer.weight.fill_(1)
    _, first = layer._int8_weight()
    layer.weight.mul_(2)
    _, second = layer._int8_weight()
    assert torch.equal(second, first * 2)
