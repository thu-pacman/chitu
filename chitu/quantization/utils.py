# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import re
from typing import Optional, Any, cast
from omegaconf import ListConfig, OmegaConf
from chitu.global_vars import get_global_args
from chitu.checkpoint_prefix import (
    CheckpointPrefix,
    CheckpointPrefixError,
    as_checkpoint_prefix,
)

# The (weight_type, act_type) pair: the quantization types of a layer. `weight_type`
# is None for an unquantized weight; `act_type` is None for no activation
# quantization.
QuantTypes = tuple[Optional[str], Optional[str]]


def _get_consistent_checkpoint_prefix_value(
    checkpoint_prefix: str | CheckpointPrefix,
    *,
    query_name: str,
    getter,
):
    checkpoint_prefix = as_checkpoint_prefix(checkpoint_prefix)
    values = {path: getter(path) for path in checkpoint_prefix.paths}
    expected_value = next(iter(values.values()))
    if all(value == expected_value for value in values.values()):
        return expected_value

    details = ", ".join(f"{path} -> {value!r}" for path, value in values.items())
    raise CheckpointPrefixError(
        f"Inconsistent checkpoint-prefix {query_name} for merged paths: {details}. "
        "Merged checkpoint tensors must use consistent quantization/backend rules."
    )


def _match_rule_for_checkpoint_prefix(checkpoint_prefix: str, rules):
    decorated_checkpoint_prefix = f".{checkpoint_prefix}."  # compatible with prefix.{name}.suffix and prefix.{name} and {name}.suffix
    for rule in rules:
        pattern = rule.get("regex")
        if not pattern:
            continue
        if not re.search(pattern, decorated_checkpoint_prefix):
            continue

        layers = rule.get("layers")
        if layers:
            match = re.search(r"layers\.(\d+)\.", decorated_checkpoint_prefix)
            if not match:
                continue
            layer_id = int(match.group(1))
            if layer_id not in layers:
                continue

        return rule
    return None


def _get_rule_kwargs_from_single_checkpoint_prefix(
    checkpoint_prefix: str,
    field_name: str,
    rules: Optional[list | ListConfig] = None,
) -> dict[str, Any]:
    if not rules:
        rules = get_global_args().models.weight_act_quant.rules

    rule = _match_rule_for_checkpoint_prefix(checkpoint_prefix, rules)
    if rule is None:
        return {}
    kwargs = rule.get(field_name) or {}
    if OmegaConf.is_config(kwargs):
        # Plain Python containers, not `ListConfig`/`DictConfig`: the Cython
        # build turns a `scale_block_shape: list` annotation into an *exact*
        # `PyList_Type` check, which a `ListConfig` fails.
        kwargs = cast(dict[str, Any], OmegaConf.to_container(kwargs, resolve=True))
    return dict(kwargs)


def _get_rule_kwargs_from_checkpoint_prefix(
    checkpoint_prefix: str | CheckpointPrefix,
    field_name: str,
    query_name: str,
    rules: Optional[list | ListConfig] = None,
) -> dict[str, Any]:
    if not rules:
        rules = get_global_args().models.weight_act_quant.rules

    return _get_consistent_checkpoint_prefix_value(
        checkpoint_prefix,
        query_name=query_name,
        getter=lambda path: _get_rule_kwargs_from_single_checkpoint_prefix(
            path, field_name, rules
        ),
    )


def get_weight_quant_kwargs_from_checkpoint_prefix(
    checkpoint_prefix: str | CheckpointPrefix, rules: Optional[list | ListConfig] = None
) -> dict[str, Any]:
    """Resolve the weight-format parameters (`weight_kwargs`) a rule declares."""
    return _get_rule_kwargs_from_checkpoint_prefix(
        checkpoint_prefix,
        field_name="weight_kwargs",
        query_name="weight quant kwargs",
        rules=rules,
    )


def get_act_quant_kwargs_from_checkpoint_prefix(
    checkpoint_prefix: str | CheckpointPrefix, rules: Optional[list | ListConfig] = None
) -> dict[str, Any]:
    """Resolve the act-scheme variant parameters (`act_kwargs`) a rule declares."""
    return _get_rule_kwargs_from_checkpoint_prefix(
        checkpoint_prefix,
        field_name="act_kwargs",
        query_name="act quant kwargs",
        rules=rules,
    )


def _get_quant_types_from_single_checkpoint_prefix(
    checkpoint_prefix: str, rules={}
) -> QuantTypes:
    if not rules:
        rules = get_global_args().models.weight_act_quant.rules

    rule = _match_rule_for_checkpoint_prefix(checkpoint_prefix, rules)
    if rule is None:
        return (None, None)
    return (rule.get("weight_type"), rule.get("act_type"))


def get_quant_types_from_checkpoint_prefix(
    checkpoint_prefix: str | CheckpointPrefix, rules={}
) -> QuantTypes:
    """Resolve the (weight_type, act_type) pair a checkpoint prefix is quantized with.

    Either element is None when the matched rule leaves it null: `weight_type=None`
    means an unquantized weight, `act_type=None` means no activation quantization.
    """
    if not rules:
        rules = get_global_args().models.weight_act_quant.rules

    return _get_consistent_checkpoint_prefix_value(
        checkpoint_prefix,
        query_name="quantization",
        getter=lambda path: _get_quant_types_from_single_checkpoint_prefix(path, rules),
    )


def get_on_load_source_weight_type_from_checkpoint_prefix(
    checkpoint_prefix: str | CheckpointPrefix, rules={}
) -> Optional[str]:
    """Resolve the weight format the checkpoint tensors are stored in.

    A rule with `from_weight_type` declares a checkpoint to convert on load, so the
    source format is that field; otherwise the checkpoint is native to the rule's
    `weight_type`. Used by the load-time casting of quantized checkpoint tensors.
    """
    if not rules:
        rules = get_global_args().models.weight_act_quant.rules

    def _get_from_single_prefix(path: str) -> Optional[str]:
        rule = _match_rule_for_checkpoint_prefix(path, rules)
        if rule is None:
            return None
        if "from_weight_type" in rule:
            return rule.get("from_weight_type")
        return rule.get("weight_type")

    return _get_consistent_checkpoint_prefix_value(
        checkpoint_prefix,
        query_name="on-load source weight type",
        getter=_get_from_single_prefix,
    )


def _get_backend_from_single_checkpoint_prefix(checkpoint_prefix: str, rules={}) -> str:
    if not rules:
        rules = get_global_args().models.backend_config.rules

    rule = _match_rule_for_checkpoint_prefix(checkpoint_prefix, rules)
    if rule is None:
        return "default"
    return rule["backend"]


def get_backend_from_checkpoint_prefix(
    checkpoint_prefix: str | CheckpointPrefix, rules={}
) -> str:
    if not rules:
        rules = get_global_args().models.backend_config.rules

    return _get_consistent_checkpoint_prefix_value(
        checkpoint_prefix,
        query_name="backend",
        getter=lambda path: _get_backend_from_single_checkpoint_prefix(path, rules),
    )


def get_layer_id_from_checkpoint_prefix(checkpoint_prefix: str, rules={}) -> int:
    if not rules:
        rules = get_global_args().models.weight_act_quant.rules
    checkpoint_prefix = f".{checkpoint_prefix}."  # compatible with prefix.{name}.suffix and prefix.{name} and {name}.suffix
    for rule in rules:
        pattern = rule.get("regex")
        if pattern and re.search(pattern, checkpoint_prefix):
            layers = rule.get("layers")
            if layers:
                match = re.search(r"layers\.(\d+)\.", checkpoint_prefix)
                if match:
                    layer_id = int(match.group(1))
                    if layer_id in layers:
                        return layer_id
            return 0
    return -1


def collect_layers_by_type(type_list: list[str] | ListConfig, rules) -> list[int]:
    layer_set = set()
    for rule in rules:
        if rule.get("weight_type") in type_list:
            layers = rule.get("layers")
            if layers:
                layer_set.update(layers)
    return sorted(layer_set)
