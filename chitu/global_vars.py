# SPDX-FileCopyrightText: 2022 NVIDIA CORPORATION
# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Megatron-LM
#
# This file has adaption of open-source code from the following sources:
# - https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/global_vars.py

import operator
import os
import time
import functools
import copy
from logging import getLogger
from typing import Any, Optional

import torch
from omegaconf import ListConfig, OmegaConf
import re

from chitu.boot.arg_utils import apply_multi_inst_override, resolve_default_args
from chitu.device_type import has_native_fp8, is_hopper

from chitu.schemas.check import check_config_types
from chitu.schemas.serve_config import ServeConfig, StaticConfig
from chitu.schemas.utils import ModelConfigResolver
from chitu.quant_kwargs import validate_quant_kwargs

logger = getLogger(__name__)

from chitu.optdep import triton, numa, deep_ep

_RAW_GLOBAL_ARGS: Optional[ServeConfig] = None
_GLOBAL_ARGS = None
_GLOBAL_TIMERS = None
_GLOBAL_MEMORY_BUFFER = None
_GLOBAL_SLOT_HANDLE = None
_GLOBAL_DEBUG: bool = False
_GLOBAL_INSTANCE_ID: int = -1
_GLOBAL_RANK_ID: int = 0


def get_global_memory_buffer():
    _ensure_var_is_initialized(_GLOBAL_MEMORY_BUFFER, "global memory buffer")
    return _GLOBAL_MEMORY_BUFFER


def get_slot_handle():
    # _ensure_var_is_initialized(_GLOBAL_SLOT_HANDLE, "slot_handle")
    return _GLOBAL_SLOT_HANDLE


def set_global_variables(global_args=None, debug=False):
    _set_debug(debug)
    set_global_args(global_args)
    _set_timers()
    multi_inst_args = get_global_args().multi_inst
    if multi_inst_args.inst_id is not None:
        _set_instance_id(multi_inst_args.inst_id)


def expand_layers(spec):
    layers = set()
    for item in spec:
        if isinstance(item, int):
            layers.add(item)
        elif isinstance(item, str) and "-" in item:
            lo, hi = item.split("-", 1)
            lo, hi = int(lo), int(hi)
            layers.update(range(lo, hi + 1))
        else:
            raise ValueError(f"Invalid layer spec: {item!r}")
    return sorted(layers)


# The complete field sets of the quantization config structures. A field outside
# a set is a misconfiguration - a field name from an incompatible config revision,
# or a typo - and would otherwise be silently ignored, leaving the rule to run with
# defaults or not at all.
_QUANT_CONFIG_ENTRY_FIELDS = frozenset({"model", "rules"})
# `regex` matches checkpoint prefixes; `weight_type`/`weight_kwargs` and
# `act_type`/`act_kwargs` select the runtime quantizations; `layers` narrows a rule
# to layers; `from_weight_type`/`from_kwargs` describe an on-load conversion's
# source weight format; `backend` overrides the compute backend.
_WEIGHT_ACT_QUANT_RULE_FIELDS = frozenset(
    {
        "regex",
        "weight_type",
        "weight_kwargs",
        "act_type",
        "act_kwargs",
        "layers",
        "from_weight_type",
        "from_kwargs",
        "backend",
    }
)
# `regex` matches cache-slot names; `type` is the KV-cache quantization.
_KV_QUANT_RULE_FIELDS = frozenset({"regex", "type"})


def set_quant_variables(global_args=None):
    """
    Resolve the weight/activation quantization and the KV-cache quantization selected for the
    model.

    `models.weight_act_quant` and `models.kv_quant` come from the Hydra config groups of the same
    names (`chitu/config/models/weight_act_quant/` and `chitu/config/models/kv_quant/`). A config
    file of either group is a list of entries `{model: <regex>, rules: [...]}`; the first entry
    whose `model` matches the model name is the one selected for the model.

    Every rule carries its own types; there is no entry-level default and no inheritance
    between rules. In a `weight_act_quant` rule, `weight_type` is the weight quantization
    format and `act_type` the activation quantization scheme; either is null/omitted when
    that side is unquantized. `weight_kwargs` carries the weight format's parameters, and
    `act_kwargs` declares the variant of the act scheme; both are validated against the
    kwargs spec in `chitu.quant_kwargs`. KV-cache rules must explicitly set `type`.

    The selected entry of either option, and every rule in it, is validated against its
    complete field set: an unknown field would otherwise be silently ignored, leaving the
    rule to run with defaults or not at all. Beyond that, the KV-cache rules are used as
    written, with only the presence of their `type` validated.

    On return, `models.weight_act_quant` is `{rules}` and `models.kv_quant` is `{rules}`.
    The weight/activation rules are normalized: every rule carries `weight_type`,
    `act_type`, `weight_kwargs`, `act_kwargs` and an expanded `layers`.
    """
    if global_args is None:
        return

    models = global_args.get("models", {})
    model_name = models.get("name")
    assert isinstance(model_name, str)
    model_name = model_name.lower()

    def _check_is_list(option_name: str):
        node = models.get(option_name, None)
        if node is not None and not isinstance(node, (ListConfig, list)):
            # The known way to get here is `+models.<option_name>=<group-name>` on the CLI,
            # which assigns the plain group name instead of merging the group's config, so the
            # message points at the two working forms.
            raise ValueError(
                f"`models.{option_name}` must be a list, got "
                f"{type(node).__name__} {node!r}. Set it via a `defaults` entry in a model "
                f"config (e.g. `{option_name}: none`) or a list-value CLI override."
            )

    def _replace_option(option_name: str, value: dict):
        OmegaConf.set_struct(models, False)
        models[option_name] = value
        OmegaConf.set_struct(models, True)

    def _normalize_weight_act_rule(rule):
        """Fill absent type/kwargs fields, and expand `layers` if present."""
        unknown_fields = set(rule.keys()) - _WEIGHT_ACT_QUANT_RULE_FIELDS
        if unknown_fields:
            raise ValueError(
                f"Unknown field(s) {sorted(unknown_fields)} in a "
                f"`models.weight_act_quant` rule (regex: {rule.get('regex')!r}); "
                f"the rule fields are {sorted(_WEIGHT_ACT_QUANT_RULE_FIELDS)}."
            )
        OmegaConf.set_struct(rule, False)
        rule.weight_type = rule.get("weight_type", None)
        rule.act_type = rule.get("act_type", None)
        rule.weight_kwargs = rule.get("weight_kwargs", {})
        rule.act_kwargs = rule.get("act_kwargs", {})
        validate_quant_kwargs(
            rule.weight_type, rule.weight_kwargs, rule.act_type, rule.act_kwargs
        )
        if "layers" in rule:
            rule.layers = expand_layers(rule.get("layers", []))
        OmegaConf.set_struct(rule, True)
        return rule

    def _rules_for_model(option_name: str):
        """Return the rules that `models.<option_name>` selects for the model."""
        entries = models.get(option_name, None)
        if entries is None:
            return []

        entry = next(
            (
                e
                for e in entries
                if (pattern := e.get("model", "")) and re.match(pattern, model_name)
            ),
            None,
        )
        if entry is None:
            raise ValueError(
                f"No entry in `models.{option_name}` matches model name {model_name!r}: "
                f"{[e.get('model', '') for e in entries]}"
            )

        unknown_fields = set(entry.keys()) - _QUANT_CONFIG_ENTRY_FIELDS
        if unknown_fields:
            raise ValueError(
                f"Unknown field(s) {sorted(unknown_fields)} in the "
                f"`models.{option_name}` entry selected for model name "
                f"{model_name!r}; the entry fields are "
                f"{sorted(_QUANT_CONFIG_ENTRY_FIELDS)}."
            )

        return list(entry.get("rules", []))

    _check_is_list("weight_act_quant")
    _check_is_list("kv_quant")

    if models.get("weight_act_quant", None) is None:
        _replace_option("weight_act_quant", {"rules": []})
    else:
        _replace_option(
            "weight_act_quant",
            {
                "rules": [
                    _normalize_weight_act_rule(rule)
                    for rule in _rules_for_model("weight_act_quant")
                ]
            },
        )

    if models.get("kv_quant", None) is None:
        _replace_option("kv_quant", {"rules": []})
    else:
        kv_rules = _rules_for_model("kv_quant")
        for rule in kv_rules:
            unknown_fields = set(rule.keys()) - _KV_QUANT_RULE_FIELDS
            if unknown_fields:
                raise ValueError(
                    f"Unknown field(s) {sorted(unknown_fields)} in a "
                    f"`models.kv_quant` rule (regex: {rule.get('regex')!r}); "
                    f"the rule fields are {sorted(_KV_QUANT_RULE_FIELDS)}."
                )
        if any(rule.get("type", None) is None for rule in kv_rules):
            raise ValueError(
                f"Rules in `models.kv_quant` must explicitly set `type`: {kv_rules}"
            )
        _replace_option("kv_quant", {"rules": kv_rules})


def set_backend_variables(global_args=None):
    if global_args is None:
        return

    models = global_args.get("models", {})
    model_name = models.get("name")
    assert isinstance(model_name, str)

    model_name = model_name.lower()
    if models.get("backend_config", None) is None:
        OmegaConf.set_struct(models, False)
        models["backend_config"] = {"rules": []}
        OmegaConf.set_struct(models, True)
        return

    backend_config = {"rules": []}
    backend_list = models.backend_config.get("backend", [])

    for config in backend_list:
        pattern = config.get("model", "")
        if pattern != "":
            if re.match(pattern, model_name):
                rules = config.get("rules", [])
                backend_config["rules"] = []
                for index, rule in enumerate(rules):
                    backend = rule.get("backend", "default")
                    layers = expand_layers(rule.get("layers", []))
                    OmegaConf.set_struct(rule, False)
                    rule.backend = backend
                    rule.layers = layers
                    OmegaConf.set_struct(rule, True)
                    backend_config["rules"].append(rule)
                models.backend_config = backend_config
                return

    models.backend_config = backend_config


def resolve_full_default_args(args):
    """
    This function provides default args resolving in addition to `esolve_default_args`. The
    additional part can't be done in boot phase.
    """

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))

    args = resolve_default_args(args)

    if args.infer.device_ids is None:
        args.infer.device_ids = [i % local_world_size for i in range(world_size)]
    if len(args.infer.device_ids) != world_size:
        raise ValueError(
            f"len(infer.device_ids) ({len(args.infer.device_ids)}) must be equalt to world_size ({world_size})"
        )

    model_resolver = ModelConfigResolver()
    args.models = StaticConfig(
        model_resolver.process_config_dict(args.models, args.models.ckpt_dir)
    )

    if args.infer.bind_process_to_cpu != "none":
        if not numa:
            logger.warning(
                "Optional dependency '[numa]' is mising. Disabling NUMA binding."
            )
            args.infer.bind_process_to_cpu = "none"
        elif not numa.available():
            logger.warning(
                "NUMA is not support on this OS or hardware platform. Disabling NUMA binding."
            )
            args.infer.bind_process_to_cpu = "none"
    if (
        args.infer.bind_process_to_cpu == "one_numa_per_rank"
        and numa.get_max_node() + 1 < local_world_size
    ):
        logger.warning(
            "Disable NUMA binding due to insufficient NUMA nodes. Is is an inefficient setting of CPU inference."
        )
        args.infer.bind_process_to_cpu = "none"

    if args.infer.use_cuda_graph == "auto":
        if args.models.name in {
            "Mixtral-8x7B-Instruct-v0.1",
            "Qwen3-30B-A3B-mix-fp4-fp8",
        }:
            args.infer.use_cuda_graph = False
        elif (
            args.infer.ep_size > 1
            and args.infer.dp_size > 1
            and (args.infer.tp_size > 1 or not deep_ep)
        ):
            args.infer.use_cuda_graph = False
        elif args.infer.attn_type == "ref":
            args.infer.use_cuda_graph = False
        elif args.infer.op_impl == "cpu":
            args.infer.use_cuda_graph = False
        elif (
            args.models is not None
            and str(args.models).find("'backend': 'cpuinfer'") != -1
        ):
            args.infer.use_cuda_graph = False
        else:
            args.infer.use_cuda_graph = True

    if (
        args.models.type
        in {"deepseek-v3", "glm-5-2", "glm-5-4", "glm-5-next", "kimi-k3"}
    ) and args.models.get("index_topk", None) is not None:
        from chitu.dsa_indexer_backend import (
            HYGON_INDEXER_MAX_MTP_SIZE,
            support_indexer_deepgemm,
            support_indexer_hygon,
            use_fp8_dsa_indexer_kv,
            validate_indexer_config,
        )

        if args.infer.indexer_type == "auto":
            if use_fp8_dsa_indexer_kv(args):
                if support_indexer_deepgemm and args.infer.cache_type == "paged":
                    # DeepGEMMIndexer expands query rows for mtp_size > 2.
                    args.infer.indexer_type = "deepgemm"
                elif has_native_fp8() and triton:
                    args.infer.indexer_type = "triton"
                else:
                    args.infer.indexer_type = "torch"
            else:  # BF16 indexer
                if (
                    support_indexer_hygon
                    and args.infer.cache_type == "paged"
                    and args.infer.mtp_size <= HYGON_INDEXER_MAX_MTP_SIZE
                    and int(args.models.index_head_dim) == 128
                    and int(args.models.index_n_heads) in (32, 64)
                ):
                    args.infer.indexer_type = "hygon"
                elif (
                    args.models.type == "glm-5-4"
                    and args.infer.cache_type == "paged"
                    and triton
                    and is_hopper()
                ):
                    # Score the paged keys directly instead of materializing
                    # every request's long prefix at each indexer layer.
                    args.infer.indexer_type = "triton_bf16"
                elif args.infer.cache_type in ("paged", "skew"):
                    args.infer.indexer_type = "torch_bf16"
                else:
                    raise NotImplementedError(
                        "No available BF16 infer.indexer_type found"
                    )
        validate_indexer_config(args, args.infer.indexer_type)

    logger.debug(f"Auto setting configs done. Full configs are: {args}")
    return args


def _set_instance_id(instance_id: int):
    global _GLOBAL_INSTANCE_ID
    _GLOBAL_INSTANCE_ID = instance_id


def get_instance_id():
    return _GLOBAL_INSTANCE_ID


def set_rank(rank: int):
    global _GLOBAL_RANK_ID
    _GLOBAL_RANK_ID = rank


def get_rank():
    return _GLOBAL_RANK_ID


def _set_debug(debug: bool):
    global _GLOBAL_DEBUG
    _GLOBAL_DEBUG = debug


def get_debug():
    return _GLOBAL_DEBUG


def set_slot_handle(max_batch_size, pp_size):
    global _GLOBAL_SLOT_HANDLE
    # _ensure_var_is_not_initialized(_GLOBAL_SLOT_HANDLE, "slot_handle")
    _GLOBAL_SLOT_HANDLE = SlotHandle(max_batch_size, pp_size)


@functools.cache
def get_multi_inst_config(inst_id: int) -> Any:
    """Return the resolved effective config for one multi-instance."""
    _ensure_var_is_initialized(_RAW_GLOBAL_ARGS, "global args")
    cfg = apply_multi_inst_override(
        copy.deepcopy(_RAW_GLOBAL_ARGS), override_inst_id=inst_id
    )
    args = resolve_default_args(StaticConfig(cfg))
    check_config_types(args)
    return args


@functools.cache
def get_multi_inst_ids_by_role(role: str) -> list[int]:
    """Return global instance IDs whose effective config has the given role."""
    _ensure_var_is_initialized(_RAW_GLOBAL_ARGS, "global args")
    base_cfg = _RAW_GLOBAL_ARGS
    base_multi_inst = base_cfg.multi_inst
    role_ids = []
    for inst_id in range(int(base_multi_inst.n_insts)):
        cfg = apply_multi_inst_override(base_cfg, override_inst_id=inst_id)
        if cfg.multi_inst.role == role:
            role_ids.append(inst_id)
    return role_ids


@functools.cache
def _get_effective_multi_inst_roles() -> tuple[str, ...]:
    """Return effective roles for all configured instances."""
    _ensure_var_is_initialized(_RAW_GLOBAL_ARGS, "global args")
    base_cfg = _RAW_GLOBAL_ARGS
    return tuple(
        apply_multi_inst_override(base_cfg, override_inst_id=inst_id).multi_inst.role
        for inst_id in range(int(base_cfg.multi_inst.n_insts))
    )


def is_independent_multi_inst() -> bool:
    """Return True when every instance independently handles prefill and decode."""
    return all(
        role == "prefill_and_decode" for role in _get_effective_multi_inst_roles()
    )


def is_classic_pd_disagg() -> bool:
    """Return True when all instances are split into prefill-only or decode-only roles."""
    roles = _get_effective_multi_inst_roles()
    return all(role in ("prefill", "decode") for role in roles)


def is_pd_prefill_only() -> bool:
    return bool(
        is_classic_pd_disagg() and get_global_args().multi_inst.role == "prefill"
    )


def get_global_args(need_ensure=True):
    if need_ensure:
        _ensure_var_is_initialized(_GLOBAL_ARGS, "global args")
    return _GLOBAL_ARGS


def get_kv_transfer_args():
    """Return the KvTransferConfig for PD disaggregation KV transfer.

    No fallback — crashes if config is missing (expected in PD mode).
    """
    return get_global_args().multi_inst.pd_disaggregation.kv_transfer


def get_launch_timeout() -> float:
    """Seconds a startup wait involving a peer process is allowed to take.

    Instances use it to wait for the Router and for the peer Prefill/Decode
    instances, which may be started separately and later.
    """
    args = get_global_args()
    assert args is not None
    return float(args.multi_inst.router.launch_timeout)


def set_global_args(raw_args, need_ensure=True, need_preprocess=True):
    global _RAW_GLOBAL_ARGS
    global _GLOBAL_ARGS
    if need_ensure == True:
        _ensure_var_is_not_initialized(_RAW_GLOBAL_ARGS, "raw global args")
        _ensure_var_is_not_initialized(_GLOBAL_ARGS, "global args")
    _RAW_GLOBAL_ARGS = raw_args
    get_multi_inst_config.cache_clear()
    get_multi_inst_ids_by_role.cache_clear()
    _get_effective_multi_inst_roles.cache_clear()

    args = raw_args
    if need_preprocess:
        # Keep the original rules for each instance. Apply model overrides
        # before normalizing the rules and validating the KV-cache configuration.
        args = copy.deepcopy(raw_args)
        if args.multi_inst.inst_id is not None:
            args = apply_multi_inst_override(args)
        set_quant_variables(args)
        set_backend_variables(args)
        args = resolve_full_default_args(StaticConfig(args))
    check_config_types(args)
    _GLOBAL_ARGS = args


def get_timers():
    """Return timers."""
    _ensure_var_is_initialized(_GLOBAL_TIMERS, "timers")
    return _GLOBAL_TIMERS


def _set_timers():
    """Initialize timers."""
    global _GLOBAL_TIMERS
    _ensure_var_is_not_initialized(_GLOBAL_TIMERS, "timers")
    _GLOBAL_TIMERS = Timers()


def _set_global_memory_buffer():
    """Initialize global buffer"""
    global _GLOBAL_MEMORY_BUFFER
    _ensure_var_is_not_initialized(_GLOBAL_MEMORY_BUFFER, "global memory buffer")
    _GLOBAL_MEMORY_BUFFER = GlobalMemoryBuffer()


def _ensure_var_is_initialized(var, name):
    """Make sure the input variable is not None."""
    assert var is not None, "{} is not initialized.".format(name)


def _ensure_var_is_not_initialized(var, name):
    """Make sure the input variable is not None."""
    assert var is None, "{} is already initialized.".format(name)


class _Timer:
    """Timer."""

    def __init__(self, name):
        self.name_ = name
        self.elapsed_ = 0.0
        self.started_ = False
        self.start_time = time.time()
        self.cnt = 0

    def start(self):
        """Start the timer."""
        if not get_debug():
            return
        assert not self.started_, "timer has already been started"
        torch.cuda.synchronize()
        self.start_time = time.time()
        self.started_ = True

    def stop(self):
        """Stop the timer."""
        if not get_debug():
            return
        assert self.started_, "timer is not started"
        torch.cuda.synchronize()
        self.elapsed_ += time.time() - self.start_time
        self.started_ = False
        self.cnt += 1

    def reset(self):
        """Reset timer."""
        self.elapsed_ = 0.0
        self.started_ = False
        self.cnt = 0

    def elapsed(self, reset=True):
        """Calculate the elapsed time."""
        started_ = self.started_
        # If the timing in progress, end it first.
        if self.started_:
            self.stop()
        # Get the elapsed time.
        elapsed_ = self.elapsed_
        # Reset the elapsed time
        if reset:
            self.reset()
        # If timing was in progress, set it back.
        if started_:
            self.start()
        return elapsed_


class Timers:
    """Group of timers."""

    def __init__(self):
        self.timers = {}

    def __call__(self, name):
        if name not in self.timers:
            self.timers[name] = _Timer(name)
        return self.timers[name]

    def write(self, names, writer, iteration, normalizer=1.0, reset=False):
        """Write timers to a tensorboard writer"""
        # currently when using add_scalars,
        # torch.utils.add_scalars makes each timer its own run, which
        # polutes the runs list, so we just add each as a scalar
        assert normalizer > 0.0
        for name in names:
            value = self.timers[name].elapsed(reset=reset) / normalizer
            writer.add_scalar(name + "-time", value, iteration)

    def log(self, names=[], normalizer=1.0, reset=True):
        """Log a group of timers."""
        if len(names) == 0:
            names = self.timers.keys()
        assert normalizer > 0.0
        string = "time (ms)"
        for name in names:
            cnt = self.timers[name].cnt
            if cnt == 0:
                continue
            elapsed_time = self.timers[name].elapsed(reset=reset) * 1000.0 / normalizer
            string += " | {}: {:.2f} {} {:.2f}".format(
                name, elapsed_time, cnt, elapsed_time / cnt
            )
        logger.info(string)


class GlobalMemoryBuffer:
    """Global buffer to avoid dynamic memory allocations.
    Caller should ensure that buffers of the same name
    are not used concurrently."""

    def __init__(self):
        self.buffer = {}

    def get_tensor(self, tensor_shape, dtype, name):
        required_len = functools.reduce(operator.mul, tensor_shape, 1)
        if (
            self.buffer.get((name, dtype), None) is None
            or self.buffer[(name, dtype)].numel() < required_len
        ):
            self.buffer[(name, dtype)] = torch.empty(
                required_len,
                dtype=dtype,
                device=torch.cuda.current_device(),
                requires_grad=False,
            )

        return self.buffer[(name, dtype)][0:required_len].view(*tensor_shape)


class SlotHandle:
    """
    split max_batch_size to micro_batch size
    max_req = 10, pp_size = 3, self.slots_size = [4, 3, 3]
    """

    def __init__(self, max_batch_size, pp_size):
        self.slots_size = self.split_slots(max_batch_size, pp_size)
        self.num_slots = len(self.slots_size)
        self.slot_idx = 0
        self.slot_start_idx = []
        self.slot_end_idx = []

        res = [0]
        for value in self.slots_size:
            res.append(res[-1] + value)
        self.slot_start_idx = res[:-1]
        self.slot_end_idx = res[1:]

    def split_slots(self, total, parts):
        result = [0] * parts
        for i in range(total):
            result[i % parts] += 1
        return result

    def get_slot_size(self, idx):
        return self.slots_size[idx]

    def set_slot_idx(self, idx):
        self.slot_idx = idx

    def get_slot_idx(self):
        return self.slot_idx

    def get_slot_start_end_idx(self, idx):
        return self.slot_start_idx[idx], self.slot_end_idx[idx]

    def get_current_slot_start_end_idx(self):
        return self.get_slot_start_end_idx(self.slot_idx)


def get_rank_cuda_device(args, rank: int) -> Optional[torch.device]:
    """Return the CUDA device that ``rank`` should use, according to
    ``infer.device_ids[rank]``.

    Returns ``None`` when the caller should let torch pick the device by
    itself: for the CPU op implementation, or when ``infer.device_ids`` is not
    filled in yet (the raw config keeps it ``None`` until preprocessing
    expands it). On Ascend, ``transfer_to_npu`` maps the returned ``cuda``
    device to the NPU device of the same index.
    """
    if args.infer.op_impl == "cpu":
        return None
    device_ids = args.infer.device_ids
    if device_ids is None or rank >= len(device_ids):
        return None
    return torch.device("cuda", device_ids[rank])


def get_process_group_device(args, rank: int) -> Optional[torch.device]:
    """Return the device to bind the NCCL process group to, or ``None`` to let
    torch bind the group lazily.

    torch>=2.16 binds the group to ``cuda:LOCAL_RANK % device_count`` when no
    device is given, which is wrong for ``infer.device_ids`` mappings like
    [2, 3]. Return this rank's device only when the lazy binding would pick a
    different one. When both agree, return ``None``: the eager binding
    allocates the NCCL communicator (about half a GiB, outside torch's
    allocator) before the KV cache is sized, which shrinks the cache on
    memory-tight setups and can force mid-generation evictions, while the lazy
    binding allocates it from the slack after the cache.
    """
    device = get_rank_cuda_device(args, rank)
    if device is None:
        return None
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if device.index == local_rank % torch.cuda.device_count():
        return None
    return device


def set_cuda_device():
    """Set the CUDA device for the current process/thread.

    Uses ``infer.device_ids[global_rank]`` to determine the device
    Must be called in every new thread entry point that interacts with CUDA.
    """
    rank = int(os.environ.get("RANK", 0))
    args = get_global_args()
    torch.cuda.set_device(args.infer.device_ids[rank])
