# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import glob
import os

import yaml

import chitu
import chitu.schemas  # noqa: F401 -- register the Hydra config schema
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from chitu.global_vars import set_quant_variables


def _set_quant_variables(weight_act_quant=..., kv_quant=..., name="Test-Model"):
    models = {"name": name}
    if weight_act_quant is not ...:
        models["weight_act_quant"] = weight_act_quant
    if kv_quant is not ...:
        models["kv_quant"] = kv_quant
    cfg = OmegaConf.create({"models": models})
    set_quant_variables(cfg)
    return cfg.models


def test_set_quant_variables_selects_entries_by_model_name():
    # Both options select the first entry whose `model` pattern matches the model name.
    weight_act_quant = [
        {
            "model": "deepseek",
            "rules": [{"regex": r"\.mlp\.", "weight_type": "blockfp4"}],
        },
        {"model": ".", "rules": [{"regex": r"layers\.", "weight_type": "mxfp4"}]},
    ]
    kv_quant = [
        {"model": "deepseek", "rules": [{"regex": "^indexer_k$", "type": "a"}]},
        {"model": ".", "rules": [{"regex": "^indexer_k$", "type": "b"}]},
    ]

    models = _set_quant_variables(weight_act_quant, kv_quant, name="DeepSeek-R1")
    assert [rule.regex for rule in models.weight_act_quant.rules] == [r"\.mlp\."]
    # Every rule carries its own types; there is no entry-level default.
    assert [rule.weight_type for rule in models.weight_act_quant.rules] == ["blockfp4"]
    assert [rule.type for rule in models.kv_quant.rules] == ["a"]

    models = _set_quant_variables(weight_act_quant, kv_quant, name="Qwen3-32B")
    assert [rule.regex for rule in models.weight_act_quant.rules] == [r"layers\."]
    assert [rule.weight_type for rule in models.weight_act_quant.rules] == ["mxfp4"]
    assert [rule.type for rule in models.kv_quant.rules] == ["b"]


def test_set_quant_variables_rejects_unmatched_model_name():
    # A quant config whose entries all skip the model is a misconfiguration, not "no
    # quantization".
    with pytest.raises(ValueError) as error:
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": "deepseek",
                    "rules": [
                        {
                            "regex": r"layers\.",
                            "weight_type": "mxfp4",
                            "act_type": "mxfp4",
                        }
                    ],
                }
            ],
            name="Qwen3-32B",
        )
    assert (
        "No entry in `models.weight_act_quant` matches model name 'qwen3-32b'"
        in str(error.value)
    )

    with pytest.raises(ValueError) as error:
        _set_quant_variables(
            kv_quant=[{"model": "deepseek", "rules": []}],
            name="Qwen3-32B",
        )
    assert "No entry in `models.kv_quant` matches" in str(error.value)


def test_set_quant_variables_requires_kv_rule_type():
    # Weight rules may omit `weight_type` (an unquantized weight), KV-cache rules may
    # not omit `type`.
    _set_quant_variables(
        weight_act_quant=[{"model": ".", "rules": [{"regex": r"layers\."}]}]
    )
    with pytest.raises(ValueError) as error:
        _set_quant_variables(
            kv_quant=[{"model": ".", "rules": [{"regex": "^indexer_k$"}]}]
        )
    assert "must explicitly set `type`" in str(error.value)


def test_set_quant_variables_rejects_unknown_rule_fields():
    # An unknown rule field would otherwise be silently ignored and the rule would
    # run with defaults: a field name from an older config revision (e.g. `kwargs`)
    # or a typo.
    with pytest.raises(ValueError) as error:
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": ".",
                    "rules": [
                        {
                            "regex": r"layers\.",
                            "weight_type": "blockfp8",
                            "kwargs": {"round_scale_to_pow2": True},
                        }
                    ],
                }
            ]
        )
    assert "Unknown field(s) ['kwargs']" in str(error.value)
    assert "the rule fields are" in str(error.value)

    with pytest.raises(ValueError) as error:
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": ".",
                    "rules": [
                        {
                            "regex": r"layers\.",
                            "weight_type": "blockfp8",
                            "weight_kwrags": {},
                        }
                    ],
                }
            ]
        )
    assert "Unknown field(s) ['weight_kwrags']" in str(error.value)


def test_set_quant_variables_rejects_unknown_entry_fields():
    # An unknown entry field would otherwise be silently ignored, e.g. a typo of
    # `rules` leaving the model with no rules at all.
    with pytest.raises(ValueError) as error:
        _set_quant_variables(weight_act_quant=[{"model": ".", "rules": [], "rule": []}])
    assert "Unknown field(s) ['rule']" in str(error.value)
    assert "the entry fields are" in str(error.value)

    with pytest.raises(ValueError) as error:
        _set_quant_variables(kv_quant=[{"model": ".", "rules": [], "model_": "."}])
    assert "Unknown field(s) ['model_']" in str(error.value)


def test_set_quant_variables_rejects_unknown_kv_rule_fields():
    # An unknown KV-cache rule field would otherwise be silently ignored, e.g. a
    # typo of `regex` leaving the cache slot unquantized.
    with pytest.raises(ValueError) as error:
        _set_quant_variables(
            kv_quant=[
                {
                    "model": ".",
                    "rules": [{"regex": "^k$", "type": "fp8_e5m2", "layers": []}],
                }
            ]
        )
    assert "Unknown field(s) ['layers']" in str(error.value)
    assert "the rule fields are" in str(error.value)


def test_set_quant_variables_leaves_kv_rules_as_written():
    # KV-cache rules describe cache slots with `type`, not weights/activations with
    # `weight_type`/`act_type`: the rule normalization is weight/activation-specific
    # and must not add those fields to KV-cache rules.
    models = _set_quant_variables(
        kv_quant=[
            {"model": ".", "rules": [{"regex": "^indexer_k$", "type": "fp8_e5m2"}]}
        ]
    )
    assert list(models.kv_quant.rules[0]) == ["regex", "type"]


def test_set_quant_variables_defaults():
    # Absent or null options mean "no quantization".
    for weight_act_quant in (..., None):
        for kv_quant in (..., None):
            models = _set_quant_variables(weight_act_quant, kv_quant)
            assert list(models.weight_act_quant.rules) == []
            assert list(models.kv_quant.rules) == []


def test_set_quant_variables_expands_layers():
    models = _set_quant_variables(
        weight_act_quant=[
            {
                "model": ".",
                "rules": [
                    {
                        "regex": r"layers\.",
                        "weight_type": "blockfp8",
                        "act_type": "blockfp8",
                        "layers": ["3-5", 9],
                    }
                ],
            }
        ]
    )
    assert list(models.weight_act_quant.rules[0].layers) == [3, 4, 5, 9]


def _compose_all_models():
    config_dir = os.path.join(os.path.dirname(chitu.__file__), "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        for model_file in sorted(
            glob.glob(os.path.join(config_dir, "models", "*.yaml"))
        ):
            name = os.path.basename(model_file)[:-5]
            if name == "none":
                continue
            cfg = compose(config_name="serve_config", overrides=[f"models={name}"])
            set_quant_variables(cfg)
            yield name, cfg.models


def _compose_model_rules(name):
    config_dir = os.path.join(os.path.dirname(chitu.__file__), "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="serve_config", overrides=[f"models={name}"])
    set_quant_variables(cfg)
    return cfg.models.weight_act_quant.rules


@pytest.mark.parametrize("name", ["MiniMax-M3-MXFP8"])
def test_m3_requests_the_official_mxfp8_scheme(name):
    # MiniMax-M3-MXFP8's official quantization is the OCP MXFP8 scheme: FP8-E4M3
    # values with per-32-block E8M0 scales on the weights and on the dynamically
    # quantized activations (vLLM's and SGLang's native MXFP8 paths compute
    # E8M0 scales on both sides). The rule requests that scheme on both sides;
    # platforms without an implementation for the E8M0 act variant fall back
    # through the act-type chain.
    rules = _compose_model_rules(name)
    (rule,) = [rule for rule in rules if rule.regex == r"layers\."]
    assert rule.weight_type == "blockfp8"
    assert rule.act_type == "blockfp8"
    assert rule.weight_kwargs.round_scale_to_pow2 is True
    assert rule.weight_kwargs.scale_block_shape == [1, 32]
    assert rule.act_kwargs.round_scale_to_pow2 is True
    assert rule.act_kwargs.scale_block_size == 32


@pytest.mark.parametrize(
    "name, act_scale_block_size",
    [
        ("DeepSeek-V4-Flash", None),
        ("DeepSeek-V4-Pro", None),
        ("DeepSeek-V4.1-Flash", 32),
    ],
)
def test_deepseek_v4_experts_request_the_official_fp8_act_scheme(
    name, act_scale_block_size
):
    # DeepSeek-V4's official expert quantization is w-mxfp4-a-fp8: MXFP4 weights
    # with FP8-e4m3 activations quantized per token in 128-wide groups along K
    # and UE8M0 (power-of-2) scales - the same activation scheme as the model's
    # blockfp8 layers (DeepSeek's reference inference runs `act_quant` with
    # `scale_fmt="ue8m0"` before `fp4_gemm`). The V4.1 series uses the same
    # scheme with 32-wide act groups (matching its [32, 32] weight blocks).
    # The rule must request that scheme; requesting the mxfp4 (W4A4) top of the
    # fallback chain would misdeclare the model and select W4A4 kernels once
    # they support `swiglu_limit`. The act group is declared for V4.1 because
    # the W4A8 fallback's default group (128) would misdeclare it; V4's
    # undeclared group matches the fallback's default.
    rules = _compose_model_rules(name)
    (experts_rule,) = [rule for rule in rules if rule.regex == r"\.ffn\.experts\."]
    assert experts_rule.weight_type == "mxfp4"
    assert experts_rule.act_type == "blockfp8"
    assert experts_rule.act_kwargs.round_scale_to_pow2 is True
    if act_scale_block_size is None:
        assert "scale_block_size" not in experts_rule.act_kwargs
    else:
        assert experts_rule.act_kwargs.scale_block_size == act_scale_block_size


def test_act_kwargs_keys_are_validated_per_act_type():
    # Act kwargs describe variants of the act scheme; a key the act type does
    # not define (or any key on an act type without variants) is a
    # misconfiguration and must fail at config resolution, not at runtime.
    with pytest.raises(ValueError, match="not valid for act_type 'blockfp8'"):
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": ".",
                    "rules": [
                        {
                            "regex": r"layers\.",
                            "weight_type": "mxfp4",
                            "act_type": "blockfp8",
                            "act_kwargs": {"no_such_key": True},
                        }
                    ],
                }
            ]
        )
    with pytest.raises(ValueError, match="not valid for act_type 'mxfp4'"):
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": ".",
                    "rules": [
                        {
                            "regex": r"layers\.",
                            "weight_type": "mxfp4",
                            "act_type": "mxfp4",
                            "act_kwargs": {"round_scale_to_pow2": True},
                        }
                    ],
                }
            ]
        )
    # The valid form fills `act_kwargs` on every rule.
    models = _set_quant_variables(
        weight_act_quant=[
            {
                "model": ".",
                "rules": [
                    {
                        "regex": r"layers\.",
                        "weight_type": "blockfp8",
                        "act_type": "blockfp8",
                        "weight_kwargs": {"round_scale_to_pow2": True},
                        "act_kwargs": {"round_scale_to_pow2": True},
                    }
                ],
            }
        ]
    )
    assert models.weight_act_quant.rules[0].act_kwargs.round_scale_to_pow2 is True
    assert models.weight_act_quant.rules[0].weight_kwargs.round_scale_to_pow2 is True
    # Absent kwargs normalize to empty mappings.
    models = _set_quant_variables(
        weight_act_quant=[
            {"model": ".", "rules": [{"regex": r"layers\.", "weight_type": None}]}
        ]
    )
    assert dict(models.weight_act_quant.rules[0].act_kwargs) == {}
    assert dict(models.weight_act_quant.rules[0].weight_kwargs) == {}


def test_act_type_requires_a_quantized_weight_type():
    # An unquantized weight cannot carry a quantized act scheme; the request
    # validation rejects it at config resolution.
    with pytest.raises(ValueError, match="weight_type is null"):
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": ".",
                    "rules": [
                        {
                            "regex": r"layers\.",
                            "weight_type": None,
                            "act_type": "blockfp8",
                        }
                    ],
                }
            ]
        )


def test_weight_kwargs_keys_are_validated_per_weight_type():
    # Weight kwargs describe the weight format; a key the weight type does not
    # define is a misconfiguration and must fail at config resolution.
    with pytest.raises(ValueError, match="not valid for weight_type 'blockfp8'"):
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": ".",
                    "rules": [
                        {
                            "regex": r"layers\.",
                            "weight_type": "blockfp8",
                            "act_type": "blockfp8",
                            "weight_kwargs": {"scale_block_shap": [128, 128]},
                        }
                    ],
                }
            ]
        )
    # Unquantized rules accept the module construction parameters that ride
    # the field (`bias`), but no weight-format keys.
    with pytest.raises(ValueError, match="not valid for weight_type None"):
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": ".",
                    "rules": [
                        {
                            "regex": r"layers\.",
                            "weight_type": None,
                            "weight_kwargs": {"block_size": 32},
                        }
                    ],
                }
            ]
        )


def test_required_weight_kwargs_are_validated():
    # q4km has no default `ggml_type` (the GGML block type is a checkpoint
    # property), so a q4km rule without it must fail at config resolution.
    with pytest.raises(ValueError, match="required for weight_type 'q4km'"):
        _set_quant_variables(
            weight_act_quant=[
                {
                    "model": ".",
                    "rules": [{"regex": r"layers\.", "weight_type": "q4km"}],
                }
            ]
        )
    models = _set_quant_variables(
        weight_act_quant=[
            {
                "model": ".",
                "rules": [
                    {
                        "regex": r"layers\.",
                        "weight_type": "q4km",
                        "weight_kwargs": {"ggml_type": "q6k"},
                    }
                ],
            }
        ]
    )
    assert models.weight_act_quant.rules[0].weight_kwargs.ggml_type == "q6k"


def test_all_model_configs_resolve_quant_options():
    # Every model config must compose and resolve both quantization options, with the
    # invariants the rest of the code relies on.
    n_models = 0
    for name, models in _compose_all_models():
        n_models += 1
        for rule in models.weight_act_quant.rules:
            assert "weight_type" in rule, (name, rule)
            assert "act_type" in rule, (name, rule)
            if rule.weight_type is None:
                assert rule.act_type is None, (name, rule)
            if "layers" in rule:
                assert all(isinstance(layer, int) for layer in rule.layers), (
                    name,
                    rule,
                )
        for rule in models.kv_quant.rules:
            assert rule.type is not None, (name, rule)
            assert rule.type in {
                "fp8_pertensor",
                "fp8_pertoken_dsa",
                "fp8_pertoken_indexer",
                "fp8_e5m2",
            }, (name, rule)
    assert n_models > 0


def _kv_quant_types(models):
    return [rule.type for rule in models.kv_quant.rules]


def test_kv_quant_variants_inherit_weights_and_only_change_kv_quant():
    resolved = {name: models for name, models in _compose_all_models()}

    # The KV-cache quantization of a `-kv` variant must come from the `kv_quant` group alone.
    # E.g., GLM-5.3-FP8-kv is GLM-5.3's weight quantization plus FP8 main and indexer KV
    # caches.
    def weight_rules(name):
        return OmegaConf.to_container(resolved[name].weight_act_quant, resolve=True)

    for variant, base in [
        ("GLM-5-FP8-kv", "GLM-5-FP8"),
        ("GLM-5.1-FP8-kv", "GLM-5.1-FP8"),
        ("GLM-5.2-FP8-kv", "GLM-5.2-FP8"),
        ("GLM-5.3-FP8-kv", "GLM-5.3"),
        ("DeepSeek-V3.2-kv-fp8", "DeepSeek-V3.2"),
        ("GLM-5.2-W8A8-FP8-kv", "GLM-5.2-W8A8"),
        ("Kimi-K2.7-Code-kv-e5m2", "Kimi-K2.7-Code"),
    ]:
        assert weight_rules(variant) == weight_rules(base), variant

    assert _kv_quant_types(resolved["GLM-5.3-FP8-kv"]) == [
        "fp8_pertoken_dsa",
        "fp8_pertoken_indexer",
    ]
    assert _kv_quant_types(resolved["Qwen3-30B-A3B-fp8-kv"]) == [
        "fp8_pertensor",
        "fp8_pertensor",
    ]
    assert _kv_quant_types(resolved["Kimi-K2.7-Code-kv-e5m2"]) == ["fp8_e5m2"]

    # DeepSeek-V3.1/V3.2 default to an FP8 indexer K cache and an unquantized main KV cache.
    for name in ["DeepSeek-V3.1", "DeepSeek-V3.1-Terminus", "DeepSeek-V3.2-Exp"]:
        assert _kv_quant_types(resolved[name]) == ["fp8_pertoken_indexer"], name
    # ... except the int8 Ascend variant, which keeps an unquantized KV cache.
    assert _kv_quant_types(resolved["DeepSeek-V3.1-Terminus-int8-ascend"]) == []

    # Models without a KV-cache quantization config run with an unquantized KV cache.
    for name in ["Qwen3-0.6B", "GLM-5.3-Flash", "GLM-5.3-Flash-BF16"]:
        assert _kv_quant_types(resolved[name]) == [], name


def test_quant_config_files_are_entry_lists():
    # A file of either group is the entry list itself (no envelope), so Hydra composes it to
    # `models.<group>` directly.
    config_dir = os.path.join(os.path.dirname(chitu.__file__), "config", "models")
    for group in ["weight_act_quant", "kv_quant"]:
        for path in glob.glob(os.path.join(config_dir, group, "*.yaml")):
            cfg = yaml.safe_load(open(path))
            assert isinstance(cfg, list), path
            for entry in cfg:
                assert "model" in entry and "rules" in entry, (path, entry)
                allowed_keys = {"model", "rules"}
                assert set(entry) <= allowed_keys, (path, entry)
