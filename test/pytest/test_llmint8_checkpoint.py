# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from chitu.global_vars import set_global_args
from chitu.models import model_deepseek_v4
from chitu.models.model import Transformer
from chitu.models.model_deepseek_v4 import TransformerDeepSeekV4
from chitu.models.model_hf_qwen3_next import TransformerHFQwen3Next
from chitu.quantization import llmint8 as llmint8_module
from chitu.quantization.llmint8 import LLMInt8Linear, prepare_llmint8_checkpoint
from chitu.quantization.registry import QuantizationRegistry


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


def _install_fake_quant(monkeypatch):
    pytest.importorskip("bitsandbytes")
    calls = []

    def fake_int8_vectorwise_quant(weight, threshold=0.0):
        calls.append(tuple(weight.shape))
        quantized = weight.float().round().clamp(-127, 127).to(torch.int8)
        scales = torch.ones(weight.shape[0], dtype=torch.float32)
        return quantized, scales, None

    monkeypatch.setattr(
        llmint8_module.bnb.functional,
        "int8_vectorwise_quant",
        fake_int8_vectorwise_quant,
    )
    return calls


def test_prepare_llmint8_skips_embedding_weights(monkeypatch):
    rules = _make_args().models.weight_act_quant.rules
    calls = _install_fake_quant(monkeypatch)
    state_dict = {
        "model.embed_tokens.weight": torch.randn(16, 32, dtype=torch.float16),
        "layers.0.mlp.down_proj.weight": torch.randn(8, 4, dtype=torch.float16),
    }

    prepare_llmint8_checkpoint(state_dict, rules)

    assert state_dict["model.embed_tokens.weight"].dtype == torch.float16
    assert "model.embed_tokens.SCB" not in state_dict
    assert state_dict["layers.0.mlp.down_proj.weight"].dtype == torch.int8
    assert state_dict["layers.0.mlp.down_proj.SCB"].shape == (8,)
    assert calls == [(8, 4)]


def test_llmint8_merge_allowlist():
    _make_args()

    assert QuantizationRegistry.allowed_merge_qkv("layers.0.self_attn.q_proj")
    assert QuantizationRegistry.allowed_merge_gate_up("layers.0.mlp.gate_proj")


def test_llmint8_split_and_merge_tensors_roundtrip():
    rules = _make_args().models.weight_act_quant.rules

    class _DummyModel(Transformer):
        def __init__(self, params):
            torch.nn.Module.__init__(self)
            self.params = params

    model = _DummyModel(SimpleNamespace(weight_act_quant=SimpleNamespace(rules=rules)))
    weight = torch.arange(12 * 8, dtype=torch.int8).view(12, 8)
    scb = torch.arange(12, dtype=torch.float32)
    layout = torch.tensor(0, dtype=torch.uint8)
    state_dict = {
        "layers.0.self_attn.qkv_proj.weight": weight,
        "layers.0.self_attn.qkv_proj.SCB": scb,
        "layers.0.self_attn.qkv_proj.weight_format": layout,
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
    for layer in ("q_proj", "k_proj", "v_proj"):
        assert state_dict[f"layers.0.self_attn.{layer}.weight_format"].item() == 0

    Transformer.process_state_dict_for_merging_tensors(
        model,
        state_dict,
        "qkv_proj",
        ["q_proj", "k_proj", "v_proj"],
    )

    assert torch.equal(state_dict["layers.0.self_attn.qkv_proj.weight"], weight)
    assert torch.equal(state_dict["layers.0.self_attn.qkv_proj.SCB"], scb)
    assert state_dict["layers.0.self_attn.qkv_proj.weight_format"].item() == 0


def test_qwen_q_gate_split_splits_prequantized_scb_and_format():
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
    layout = torch.tensor(0, dtype=torch.uint8)
    state_dict = {
        "layers.0.self_attn.q_proj.weight": weight,
        "layers.0.self_attn.q_proj.SCB": scb,
        "layers.0.self_attn.q_proj.weight_format": layout,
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
    assert "layers.0.self_attn.attn_gate.weight_format" in state_dict

    prepare_llmint8_checkpoint(state_dict, rules)

    assert "layers.0.self_attn.q_proj.weight_format" not in state_dict
    assert "layers.0.self_attn.attn_gate.weight_format" not in state_dict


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


def test_deepseek_v4_preprocess_calls_prepare_llmint8_checkpoint(monkeypatch):
    rules = _make_args().models.weight_act_quant.rules
    dummy = SimpleNamespace(
        params=SimpleNamespace(weight_act_quant=SimpleNamespace(rules=rules)),
        ep_size=1,
        pp_size=1,
        tp_size=1,
        gpu_preprocess=False,
    )
    dummy._normalize_hf_state_dict_keys = lambda state_dict: state_dict
    dummy.process_state_dict_for_fusing_shared_experts = lambda state_dict: state_dict
    dummy.prefetch_state_dict = lambda state_dict: state_dict
    dummy.process_state_dict_for_merging_gate_up = lambda state_dict: state_dict
    dummy.process_state_dict_for_merging_experts = lambda state_dict: state_dict
    dummy.preprocess_state_dict = lambda state_dict, **kwargs: state_dict

    calls = []
    monkeypatch.setattr(
        model_deepseek_v4,
        "convert_state_dict_quantization_on_load",
        lambda state_dict, rules: state_dict,
    )
    monkeypatch.setattr(
        model_deepseek_v4,
        "prepare_llmint8_checkpoint",
        lambda state_dict, rules: calls.append((state_dict, rules)),
    )
    state_dict = {"layers.0.self_attn.wo_b.weight": torch.zeros(4, 4)}

    out = TransformerDeepSeekV4.preprocess_state_dict_parallel(dummy, state_dict)

    assert out is state_dict
    assert len(calls) == 1
    assert calls[0][0] is state_dict


def test_llmint8_fp16_weight_cache_invalidated_on_weight_change_and_to(monkeypatch):
    pytest.importorskip("bitsandbytes")
    layer = LLMInt8Linear(
        4,
        4,
        has_bias=False,
        weight_kwargs={"has_fp16_weights": True, "threshold": 6.0},
    )

    layer.state.CB = torch.zeros(4, 4, dtype=torch.int8)
    layer.state.SCB = torch.ones(4, dtype=torch.float32)
    layer._cached_weight_key = layer._weight_cache_key()
    with torch.no_grad():
        layer.weight.add_(1.0)
    layer._sync_weight_cache()
    assert layer.state.CB is None
    assert layer.state.SCB is None

    layer.state.CB = torch.zeros(4, 4, dtype=torch.int8)
    layer.state.SCB = torch.ones(4, dtype=torch.float32)
    layer._cached_weight_key = layer._weight_cache_key()
    layer.to(torch.bfloat16)
    assert layer.state.CB is None
    assert layer.state.SCB is None
