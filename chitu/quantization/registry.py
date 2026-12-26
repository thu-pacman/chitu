# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Mapping, Optional, Type, Callable
import copy
from dataclasses import dataclass
import functools
import re
from logging import getLogger
import torch
from tabulate import tabulate

from chitu.global_vars import get_global_args
from chitu.quant_kwargs import RELAXABLE_ACT_KWARGS, validate_quant_kwargs
from chitu.quantization.base import (
    QuantizedLinearBase,
    QuantizedMoeExpertsBase,
    QuantizedMoeExpertsUnmerged,
    QuantizedMoeExpertsMerged,
    QuantizedAbsorbGemmBase,
)
from chitu.quantization.utils import (
    QuantTypes,
    get_quant_types_from_checkpoint_prefix,
    get_weight_quant_kwargs_from_checkpoint_prefix,
    get_act_quant_kwargs_from_checkpoint_prefix,
    get_backend_from_checkpoint_prefix,
)
from chitu.checkpoint_prefix import CheckpointPrefix, CheckpointPrefixError
from chitu.distributed.parallel_state import get_tp_size


from chitu.optdep import torch_npu

logger = getLogger(__name__)


def is_lossless_dtype_upcast(src: torch.dtype, dst: torch.dtype) -> bool:
    """
    Check whether converting `src` to `dst` is a lossless upcast, i.e. every
    value representable in `src` is also representable in `dst` ("small type
    -> large type", e.g. fp8 -> bf16, bf16 -> fp32, int8 -> int32).

    The two dtypes must belong to the same numeric family (floating point or
    integer), and `dst` must be strictly wider than `src`.

    Used by `Transformer.preprocess_state_dict`: quantized Linear/MoeExperts/
    AbsorbGemm modules are allowed to use a dtype different from the one defined
    by their quantization method in the checkpoint, but only when loading the
    checkpoint weights into the model is a lossless upcast; such conversions
    are applied silently, regardless of `keep_dtype_in_checkpoint`.
    """
    if src == dst:
        return False
    src_is_float = torch.empty((), dtype=src).is_floating_point()
    dst_is_float = torch.empty((), dtype=dst).is_floating_point()
    if src_is_float != dst_is_float:
        return False
    return dst.itemsize > src.itemsize


@dataclass(frozen=True)
class _ObservedModuleImplRequest:
    class_type: str
    backend_type: str
    weight_type: str | None
    act_type: str | None
    weight_kwargs: Mapping[str, Any]
    act_kwargs: Mapping[str, Any]


# The guard of a registered implementation. It receives the request's weight
# kwargs and the act kwargs of the fallback step being tried - an implementation
# that cannot compute a requested variant rejects it here.
WhenGuard = Callable[[Mapping[str, Any], Mapping[str, Any]], bool]

_LinearImplEntry = tuple[Type[QuantizedLinearBase], WhenGuard, int]
_MoeExpertsUnmergedImplEntry = tuple[Type[QuantizedMoeExpertsUnmerged], WhenGuard, int]
_MoeExpertsMergedImplEntry = tuple[Type[QuantizedMoeExpertsMerged], WhenGuard, int]
_AbsorbGemmImplEntry = tuple[Type[QuantizedAbsorbGemmBase], WhenGuard, int]
_MlpImplEntry = tuple[Type[torch.nn.Module], WhenGuard, int]

# A registry key: the (weight_type, act_type) pair.
RegistryKey = tuple[Optional[str], Optional[str]]


def _display_quant_type(quant_type: str | None) -> str:
    return "none" if quant_type is None else quant_type


def _display_act_type(act_type: str | None, act_kwargs: Mapping[str, Any]) -> str:
    """Render an act type with its act kwargs, e.g. `blockfp8(round_scale_to_pow2=True)`."""
    if not act_kwargs:
        return _display_quant_type(act_type)
    rendered = ", ".join(f"{k}={v}" for k, v in act_kwargs.items())
    return f"{_display_quant_type(act_type)}({rendered})"


# The act-type fallback chain: the act types in fallback order, each step
# toward a less-quantized act scheme, ending at "none" (no activation
# quantization). The chain is a property of the act schemes alone; which
# (weight_type, act_type) pairs have implementations comes from the registry,
# and a step whose pair has no entries is simply skipped. Among equally
# quantized schemes the order is a fixed choice: mxfp4 weights try an int8-act
# implementation before an fp8-act one when both exist, so `int8_per_token`
# sorts before `blockfp8`. Act types not listed here (legacy atomic names)
# have no fallback: the requested act type must be served exactly.
_ACT_TYPE_FALLBACK_CHAIN: list[str] = [
    "blockfp4",
    "mxfp4",
    "int8_per_token",
    "blockfp8",
    "fp8_per_token",
    "none",
]


def _act_type_chain(
    act_type: str | None, act_kwargs: Mapping[str, Any]
) -> list[tuple[Optional[str], dict[str, Any]]]:
    """Resolve the act types and their act kwargs to try, starting at the
    request.

    Each element is `(act_type, act_kwargs)`, one fallback step; the caller
    pairs the act types with its weight type. The first step is the request
    itself. An act type outside `_ACT_TYPE_FALLBACK_CHAIN` has a single
    step: the request, served exactly.

    Within one act type, every declared relaxable act kwarg falls back
    through its fallback values (`RELAXABLE_ACT_KWARGS`), each strictly more
    precise than the one before. The steps enumerate the combinations of all
    declared relaxable keys in descending lexicographic order - the
    first-declared key varies slowest - so variants that are incomparable
    (e.g. `(round_scale_to_pow2=False, scale_block_size=128)` vs
    `(round_scale_to_pow2=True, scale_block_size=32)`) get a deterministic
    try order. A declared value with no fallback values does not relax.

    Each act type along the chain applies its own fallback values to the
    request's declared keys that are relaxable there; the other keys ride
    along with the request's value. The request can only declare keys its
    requested act type allows (validation rejects the rest), so a later
    act type's relaxable keys never appear unless the requested type shares
    them. The "none" step carries no act kwargs: no activation quantization
    happens there.
    """
    act_name = _display_quant_type(act_type)
    if act_name not in _ACT_TYPE_FALLBACK_CHAIN:
        return [(act_type, dict(act_kwargs))]
    steps: list[tuple[Optional[str], dict[str, Any]]] = []
    for act in _ACT_TYPE_FALLBACK_CHAIN[_ACT_TYPE_FALLBACK_CHAIN.index(act_name) :]:
        if act == "none":
            steps.append((None, {}))
            continue
        relaxable = RELAXABLE_ACT_KWARGS.get(act, {})
        riding = {k: v for k, v in act_kwargs.items() if k not in relaxable}
        # Per declared relaxable key, the values to try: the requested value
        # (if it has fallback values) followed by the more precise ones.
        sequences: list[tuple[str, list]] = []
        for key in relaxable:
            if key not in act_kwargs:
                continue
            fallback_values = relaxable[key]
            value = act_kwargs[key]
            rest = (
                list(fallback_values[fallback_values.index(value) + 1 :])
                if value in fallback_values
                else []
            )
            sequences.append((key, [value] + rest))

        # Descending lexicographic order: the first-declared key varies slowest,
        # so the later keys relax first.
        def _emit(i: int, variant: dict[str, Any]):
            if i == len(sequences):
                steps.append((act, {**riding, **variant}))
                return
            key, values = sequences[i]
            for value in values:
                variant[key] = value
                _emit(i + 1, variant)
            variant.pop(key, None)

        _emit(0, {})
    return steps


def _copy_observed_kwargs(kwargs: Mapping[str, Any]) -> Mapping[str, Any]:
    try:
        return copy.deepcopy(kwargs)
    except Exception:
        return dict(kwargs)


class QuantizationRegistry:
    """
    Registry of available quantization methods and their implementations.
    """

    # NOTE: The inner dict's key is the (weight_type, act_type) pair.
    # `weight_type` is the weight quantization format (`None` =
    # unquantized, a.k.a. "normal"); `act_type` is the activation quantization
    # scheme (`None` = none). Act-variant distinctions are not part of the
    # key: implementations express them in `when` guards, which receive the
    # act kwargs of the fallback step being tried.
    _linear_registry: dict[str, dict[RegistryKey, list[_LinearImplEntry]]] = {}
    _moe_experts_unmerged_registry: dict[
        str, dict[RegistryKey, list[_MoeExpertsUnmergedImplEntry]]
    ] = {}
    _moe_experts_merged_registry: dict[
        str, dict[RegistryKey, list[_MoeExpertsMergedImplEntry]]
    ] = {}
    _absorb_gemm_registry: dict[str, dict[RegistryKey, list[_AbsorbGemmImplEntry]]] = {}
    _mlp_registry: dict[str, dict[RegistryKey, list[_MlpImplEntry]]] = {}

    _observed_module_impl_requests: list[_ObservedModuleImplRequest] = []
    _observed_module_impl_summary_emitted = False

    _allowed_weight_type_for_merge_gate_up: list = [
        "blockfp4_merged",
        "blockfp8",
        "fp8_per_channel",
        "autoawq",
        "w8a8_per_token_per_channel_dyn",
        "mixq",
        "w4_g128_symm_a8_symm",
        "blockint4",
        "hygon_w4a8",
        "llmint8",
        None,
    ]
    _allowed_weight_type_for_merge_qkv: list = [
        "blockfp4_merged",
        "blockfp8",
        "fp8_per_channel",
        "autoawq",
        "w8a8_per_token_per_channel_dyn",
        "mixq",
        "w4_g128_symm_a8_symm",
        "hygon_w4a8",
        "llmint8",
        None,
    ]

    @classmethod
    def _get_module_registry(cls, class_type: str):
        if class_type == "linear":
            return cls._linear_registry
        if class_type == "moe_experts_unmerged":
            return cls._moe_experts_unmerged_registry
        if class_type == "moe_experts_merged":
            return cls._moe_experts_merged_registry
        if class_type == "absorb_gemm":
            return cls._absorb_gemm_registry
        raise ValueError(f"Unknown class type: {class_type}")

    @staticmethod
    def _select_module_impl(
        backend_impl,
        weight_kwargs: Mapping[str, Any],
        act_kwargs: Mapping[str, Any],
    ):
        priority: int | float = float("-inf")
        impl: Type | None = None
        availability: dict[Type, bool] = {}
        for impl_, when_, priority_ in backend_impl:
            available = when_(weight_kwargs, act_kwargs)
            availability[impl_] = available
            if available and priority_ > priority:
                impl, priority = impl_, priority_
        return impl, availability

    @classmethod
    def _select_from_chain(
        cls,
        class_type: str,
        backend_type: str,
        weight_type: str | None,
        act_type: str | None,
        act_kwargs: Mapping[str, Any],
        weight_kwargs: Mapping[str, Any],
    ):
        """Walk the act-type fallback chain and select an implementation.

        Returns `(impl, selected_act_type, selected_act_kwargs, availability)`.
        `impl` is None when no act type of the chain has an available
        implementation. `selected_act_kwargs` are the act kwargs of the fallback
        step that won - the selected implementation computes exactly the variant
        they describe. `availability` maps every impl seen along the chain to
        whether its `when` guard passed (for the selection log).
        """
        registry = cls._get_module_registry(class_type)
        backend_impls = registry.get(backend_type, {})
        availability: dict[Type, bool] = {}
        for act, pair_act_kwargs in _act_type_chain(act_type, act_kwargs):
            entries = backend_impls.get((weight_type, act))
            if not entries:
                continue
            impl, pair_availability = cls._select_module_impl(
                entries, weight_kwargs, pair_act_kwargs
            )
            availability.update(pair_availability)
            if impl is not None:
                return impl, act, pair_act_kwargs, availability
        return None, act_type, act_kwargs, availability

    @classmethod
    def _chain_entries(
        cls,
        class_type: str,
        backend_type: str,
        weight_type: str | None,
        act_type: str | None,
        act_kwargs: Mapping[str, Any],
    ) -> list[list]:
        """All registry entries along the fallback chain, in chain order."""
        registry = cls._get_module_registry(class_type)
        backend_impls = registry.get(backend_type, {})
        return [
            entries
            for entries in (
                backend_impls.get((weight_type, act))
                for act, pair_act_kwargs in _act_type_chain(act_type, act_kwargs)
            )
            if entries
        ]

    @staticmethod
    def _format_module_selection_key(
        class_type: str,
        backend_type: str,
        weight_type: str | None,
        act_type: str | None,
    ) -> str:
        return (
            f"{class_type}[backend={backend_type}, "
            f"weight={_display_quant_type(weight_type)}, "
            f"act={_display_quant_type(act_type)}]"
        )

    @classmethod
    def format_observed_quantized_module_impl_summary_lines(cls) -> list[str]:
        table = []
        seen_selection_keys = set()
        for request in cls._observed_module_impl_requests:
            selection_key = cls._format_module_selection_key(
                request.class_type,
                request.backend_type,
                request.weight_type,
                request.act_type,
            )
            if selection_key in seen_selection_keys:
                continue
            seen_selection_keys.add(selection_key)

            selected_impl, selected_act, selected_act_kwargs, availability = (
                cls._select_from_chain(
                    request.class_type,
                    request.backend_type,
                    request.weight_type,
                    request.act_type,
                    request.act_kwargs,
                    request.weight_kwargs,
                )
            )
            if selected_impl is None:
                continue

            # The act column shows the requested act type (with its act kwargs)
            # and, when the fallback chain selected another one, the selected
            # act type.
            act_column = _display_act_type(request.act_type, request.act_kwargs)
            selected_column = _display_act_type(selected_act, selected_act_kwargs)
            if selected_column != act_column:
                act_column = f"{act_column} -> {selected_column}"
            row = [
                f"{request.class_type}[backend={request.backend_type}, "
                f"weight={_display_quant_type(request.weight_type)}, "
                f"act={act_column}]"
            ]
            # An implementation registered at several variants of one act type
            # appears in several fallback steps; render it once, with the marker
            # of the step that selected it (✓ beats · beats ×).
            seen_impls: dict[Type, str] = {}
            for pair_entries in cls._chain_entries(
                request.class_type,
                request.backend_type,
                request.weight_type,
                request.act_type,
                request.act_kwargs,
            ):
                for impl_, _, _ in pair_entries:
                    if impl_ is selected_impl:
                        marker = "✓"
                    elif availability.get(impl_, False):
                        marker = "·"
                    else:
                        marker = "×"
                    if impl_ not in seen_impls or (
                        seen_impls[impl_] == "×" and marker != "×"
                    ):
                        seen_impls[impl_] = marker
            for impl_, marker in seen_impls.items():
                row.append(f"{impl_.__qualname__} {marker}")
            table.append(row)

        if not table:
            return []

        max_columns = max(len(row) for row in table)
        for row in table:
            row += [""] * (max_columns - len(row))
        return tabulate(table, tablefmt="github").splitlines()

    @classmethod
    def emit_observed_quantized_module_impl_summary(cls, target_logger=None) -> bool:
        lines = cls.format_observed_quantized_module_impl_summary_lines()
        if not lines:
            return False

        if cls._observed_module_impl_summary_emitted:
            return False
        cls._observed_module_impl_summary_emitted = True

        if target_logger is None:
            target_logger = logger
        target_logger.info(
            "Quantized module implementations selected during model build (✓ = selected; · = not selected due to priority; × = unavailable):"
        )
        for line in lines:
            target_logger.info(line)
        target_logger.info(
            "Set logging.loggers: {chitu.backend: DEBUG} in serve_config.yaml to see the full model structure, including where each selected module is used."
        )
        return True

    @classmethod
    def allowed_merge_gate_up(cls, checkpoint: str | CheckpointPrefix):
        weight_type, _ = get_quant_types_from_checkpoint_prefix(checkpoint)
        backend = get_backend_from_checkpoint_prefix(checkpoint)
        if backend == "cpuinfer":
            return False
        return (
            weight_type in QuantizationRegistry._allowed_weight_type_for_merge_gate_up
        )

    @classmethod
    def allowed_merge_qkv(
        cls,
        checkpoint: str | CheckpointPrefix,
        can_use_mla_prologue_int8: bool = False,
    ):
        weight_type, _ = get_quant_types_from_checkpoint_prefix(checkpoint)

        backend = get_backend_from_checkpoint_prefix(checkpoint)
        if backend == "cpuinfer":
            return False

        # This restriction is from
        # https://www.hiascend.com/document/detail/zh/Pytorch/710/apiref/torchnpuCustomsapi/context/torch_npu-npu_mla_prolog_v2.md
        # Should be synchronized in the following files:
        # - chitu/models/model_deepseek_v3.py
        # - chitu/quantization/registry.py
        # - chitu/ops/mla_prologue.py
        from chitu.models.registry import ModelType

        args = get_global_args()
        if (
            torch_npu
            and (weight_type is None or can_use_mla_prologue_int8)
            and args.models.type == ModelType.DEEPSEEK_V3
            and getattr(args.models, "index_topk", None) is None
            and args.infer.mla_absorb == "absorb-without-precomp"
            and torch.get_default_dtype() == torch.bfloat16
            and args.models.dim == 7168
            and args.models.q_lora_rank == 1536
            and args.models.n_heads // get_tp_size() in [8, 16, 32, 64, 128]
            and args.models.kv_lora_rank == 512
            and args.models.qk_nope_head_dim == 128
            and args.models.qk_rope_head_dim == 64
        ):
            return False  # Not merging, so we can use mla_prologue(impl=torch_npu), which is even better

        return weight_type in QuantizationRegistry._allowed_weight_type_for_merge_qkv

    @classmethod
    def _get_quantized_class(
        cls,
        class_type: str,
        weight_type: Optional[str],
        act_type: Optional[str],
        *,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        backend_type: str = "default",
    ) -> Type:
        registry = cls._get_module_registry(class_type)

        if backend_type not in registry:
            raise ValueError(f"Unknown backend impls: {backend_type}")

        # Distinguish an unknown weight type name (typo) from a known type without
        # an implementation on this platform: the former fails here for every
        # backend, the latter only fails the chain walk below.
        known_weight_types = {
            key[0] for backend_impls in registry.values() for key in backend_impls
        }
        if weight_type not in known_weight_types:
            raise ValueError(
                f"Unknown weight_type: {weight_type!r}, backend: {backend_type}"
            )

        effective_weight_kwargs = weight_quant_kwargs.get((weight_type, act_type), {})
        request_act_kwargs = act_quant_kwargs.get((weight_type, act_type), {})
        # The joined rule+model request: model-provided kwargs are not covered by
        # the rule validation in `set_quant_variables`, so validate them here.
        validate_quant_kwargs(
            weight_type, effective_weight_kwargs, act_type, request_act_kwargs
        )
        cls._observed_module_impl_requests.append(
            _ObservedModuleImplRequest(
                class_type=class_type,
                backend_type=backend_type,
                weight_type=weight_type,
                act_type=act_type,
                weight_kwargs=_copy_observed_kwargs(effective_weight_kwargs),
                act_kwargs=_copy_observed_kwargs(request_act_kwargs),
            )
        )

        impl, selected_act, selected_act_kwargs, _ = cls._select_from_chain(
            class_type,
            backend_type,
            weight_type,
            act_type,
            request_act_kwargs,
            effective_weight_kwargs,
        )
        if impl is None:
            chain = " -> ".join(
                _display_act_type(act, act_kwargs)
                for act, act_kwargs in _act_type_chain(act_type, request_act_kwargs)
            )
            raise ValueError(
                f"No available implementation for weight_type {weight_type!r}, "
                f"act_type {_display_act_type(act_type, request_act_kwargs)!r} "
                f"(tried: {chain}), backend: {backend_type}"
            )

        if weight_type is not None:

            class QuantLayerImpl(impl):
                def __init__(self, *args, **kwargs):
                    # The module records the pair it runs with - the requested
                    # weight type and the chain-selected act type - before
                    # `super().__init__()` so the kwargs spec resolution during
                    # construction reads this pair, not the class's served sets
                    # (which cannot say which of several served types this
                    # module is). Plain attribute assignment before
                    # `torch.nn.Module.__init__()` is fine; only Parameter and
                    # Module values require the initialized state.
                    self.weight_type = weight_type
                    self.act_type = selected_act
                    # The weight kwargs are the request's; the act kwargs are the
                    # selected fallback step's, so the implementation computes the
                    # act scheme the chain resolved - never a variant more
                    # aggressively quantizing than the request. An explicit
                    # constructor argument with the same name as an injected kwarg
                    # is a config conflict and raises in `super().__init__`.
                    super().__init__(
                        *args,
                        weight_kwargs=effective_weight_kwargs,
                        act_kwargs=selected_act_kwargs,
                        **kwargs,
                    )

            impl = QuantLayerImpl

        return impl

    @classmethod
    def get_quantized_linear_class(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        *,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    ) -> Type[QuantizedLinearBase]:
        """
        Get the quantized linear implementation for the specified types.

        Arguments:
            weight_type: Weight quantization format name, or None for unquantized
            act_type: Activation quantization scheme name, or None for no
                activation quantization
            weight_quant_kwargs: Nested mapping of weight-format arguments for
                specific requested type pairs. E.g.,
                `{("quant_method_x", "quant_method_x"): {"arg1": value1, ...}}`
            act_quant_kwargs: Nested mapping of act-variant arguments, same shape
                as `weight_quant_kwargs`
        Returns:
            The quantized linear class, or None if unquantized
        """

        return cls._get_quantized_class(
            "linear",
            weight_type,
            act_type,
            weight_quant_kwargs=weight_quant_kwargs,
            act_quant_kwargs=act_quant_kwargs,
        )

    @classmethod
    def get_quantized_moe_experts_class(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        *,
        merge_gate_up: bool,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    ) -> Type[QuantizedMoeExpertsBase]:
        """
        Get the quantized MoeExperts implementation for the specified types.

        Arguments:
            weight_type: Weight quantization format name, or None for unquantized
            act_type: Activation quantization scheme name, or None for no
                activation quantization
            weight_quant_kwargs: Nested mapping of weight-format arguments for
                specific requested type pairs. E.g.,
                `{("quant_method_x", "quant_method_x"): {"arg1": value1, ...}}`
            act_quant_kwargs: Nested mapping of act-variant arguments, same shape
                as `weight_quant_kwargs`
            merge_gate_up: Whether to merge gate and up projection.
        Returns:
            The quantized moe class, or None if unquantized
        """

        return cls._get_quantized_class(
            "moe_experts_merged" if merge_gate_up else "moe_experts_unmerged",
            weight_type,
            act_type,
            weight_quant_kwargs=weight_quant_kwargs,
            act_quant_kwargs=act_quant_kwargs,
        )

    @classmethod
    def get_quantized_absorb_gemm_class(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        *,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    ) -> Type[QuantizedAbsorbGemmBase]:
        """
        Get the quantized AbsorbGemm implementation for the specified types.

        Arguments:
            weight_type: Weight quantization format name, or None for unquantized
            act_type: Activation quantization scheme name, or None for no
                activation quantization
            weight_quant_kwargs: Nested mapping of weight-format arguments for
                specific requested type pairs. E.g.,
                `{("quant_method_x", "quant_method_x"): {"arg1": value1, ...}}`
            act_quant_kwargs: Nested mapping of act-variant arguments, same shape
                as `weight_quant_kwargs`
        Returns:
            The quantized AbsorbGemm class, or None if unquantized
        """

        return cls._get_quantized_class(
            "absorb_gemm",
            weight_type,
            act_type,
            weight_quant_kwargs=weight_quant_kwargs,
            act_quant_kwargs=act_quant_kwargs,
        )

    @classmethod
    def _get_quantized_class_from_global_args(
        cls,
        class_type: str,
        *,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        checkpoint_prefix: str | CheckpointPrefix = "",
    ) -> Type:
        weight_type, act_type = get_quant_types_from_checkpoint_prefix(
            checkpoint_prefix
        )
        if weight_type is not None:
            weight_kwargs_from_user = weight_quant_kwargs.get(
                (weight_type, act_type), {}
            )
            act_kwargs_from_user = act_quant_kwargs.get((weight_type, act_type), {})
        else:
            weight_kwargs_from_user = {}
            act_kwargs_from_user = {}
        weight_kwargs_from_rules = get_weight_quant_kwargs_from_checkpoint_prefix(
            checkpoint_prefix
        )
        act_kwargs_from_rules = get_act_quant_kwargs_from_checkpoint_prefix(
            checkpoint_prefix
        )
        joined_weight_kwargs = {**weight_kwargs_from_rules, **weight_kwargs_from_user}
        joined_act_kwargs = {**act_kwargs_from_rules, **act_kwargs_from_user}
        joined_weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]]
        joined_act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]]
        if weight_type is not None:
            joined_weight_quant_kwargs = {(weight_type, act_type): joined_weight_kwargs}
            joined_act_quant_kwargs = {(weight_type, act_type): joined_act_kwargs}
        else:
            joined_weight_quant_kwargs = {}
            joined_act_quant_kwargs = {}
        return cls._get_quantized_class(
            class_type,
            weight_type,
            act_type,
            weight_quant_kwargs=joined_weight_quant_kwargs,
            act_quant_kwargs=joined_act_quant_kwargs,
            backend_type=get_backend_from_checkpoint_prefix(checkpoint_prefix),
        )

    @classmethod
    def get_quantized_linear_class_from_global_args(
        cls,
        *,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        checkpoint_prefix: str | CheckpointPrefix = "",
    ) -> Type[QuantizedLinearBase]:
        return cls._get_quantized_class_from_global_args(
            "linear",
            weight_quant_kwargs=weight_quant_kwargs,
            act_quant_kwargs=act_quant_kwargs,
            checkpoint_prefix=checkpoint_prefix,
        )

    @classmethod
    def get_quantized_moe_experts_class_from_global_args(
        cls,
        *,
        merge_gate_up: bool,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        checkpoint_prefix: str | CheckpointPrefix = "",
    ) -> Type[QuantizedMoeExpertsBase]:
        return cls._get_quantized_class_from_global_args(
            "moe_experts_merged" if merge_gate_up else "moe_experts_unmerged",
            weight_quant_kwargs=weight_quant_kwargs,
            act_quant_kwargs=act_quant_kwargs,
            checkpoint_prefix=checkpoint_prefix,
        )

    @classmethod
    def get_quantized_absorb_gemm_class_from_global_args(
        cls,
        *,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        checkpoint_prefix: str | CheckpointPrefix = "",
    ) -> Type[QuantizedAbsorbGemmBase]:
        return cls._get_quantized_class_from_global_args(
            "absorb_gemm",
            weight_quant_kwargs=weight_quant_kwargs,
            act_quant_kwargs=act_quant_kwargs,
            checkpoint_prefix=checkpoint_prefix,
        )

    @classmethod
    def get_quantized_mlp_class_from_global_args(
        cls,
        *,
        default_class: Type[torch.nn.Module],
        merge_gate_up: bool,
        checkpoint_prefix: str | CheckpointPrefix,
        weight_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        act_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    ) -> Type[torch.nn.Module]:
        """Select a whole-MLP implementation or the caller's Linear-based MLP.

        Specialized implementations require merged gate/up and consistent
        quantization, kwargs and backend rules across all three projections.
        The default class resolves its Linear implementations independently.
        """
        if not merge_gate_up:
            return default_class
        projections = CheckpointPrefix(checkpoint_prefix) / CheckpointPrefix.merged(
            "gate_proj", "up_proj", "down_proj"
        )
        try:
            implementation = cls._get_quantized_class_from_global_args(
                "mlp",
                weight_quant_kwargs=weight_quant_kwargs,
                act_quant_kwargs=act_quant_kwargs,
                checkpoint_prefix=projections,
            )
        except CheckpointPrefixError:
            return default_class
        return implementation if implementation is not None else default_class

    @classmethod
    def register_mlp(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        implementation: Optional[Type[torch.nn.Module]] = None,
        *,
        backend_type: str = "default",
        when: WhenGuard = lambda weight_kwargs, act_kwargs: True,
        priority: int = 0,
    ):
        """Register a whole-MLP implementation using the same selection rules as Linear/MoE.

        Implementations accept the caller's MLP constructor arguments in
        addition to quantization kwargs, and preserve its checkpoint names.
        """
        if implementation is None:
            return functools.partial(
                cls.register_mlp,
                weight_type,
                act_type,
                backend_type=backend_type,
                when=when,
                priority=priority,
            )
        key = (weight_type, act_type)
        cls._mlp_registry.setdefault(backend_type, {}).setdefault(key, []).append(
            (implementation, when, priority)
        )
        return implementation

    @classmethod
    def register_linear(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        implementation: Optional[Type[QuantizedLinearBase]] = None,
        *,
        backend_type: str = "default",
        when: WhenGuard = lambda weight_kwargs, act_kwargs: True,
        priority: int = 0,
    ) -> Callable | Type[QuantizedLinearBase]:
        """
        Register a new quantization Linear layer.

        Arguments:
            weight_type: Name of the weight quantization format. None for
                non-quantized layer.
            act_type: Name of the activation quantization scheme. None for no
                activation quantization.
            act_kwargs: The act-scheme variant this implementation computes (the
                relaxable act-kwargs subset; see `RELAXABLE_ACT_KWARGS`). An
                implementation serving several variants registers once per
                variant.
            implementation: Implementation class. If None, return a partial function as
                a decorator.
            when: Only select this implementation if the `when` function returns
                True. The guard receives the weight and act kwargs of the
                fallback step being tried, so it is also where act-variant
                distinctions live: an implementation that computes one fixed
                act variant (does not route the received act kwargs) rejects
                the other variants here; one that routes them serves every
                variant with a plain availability guard.
                The `when` function receives the request's weight kwargs and the act
                kwargs of the fallback step being tried.
            proiority: When multiple implementations match, the one with the highest
                priority will be selected.
        """
        if implementation is None:
            return functools.partial(
                cls.register_linear,
                weight_type,
                act_type,
                backend_type=backend_type,
                when=when,
                priority=priority,
            )
        key = (weight_type, act_type)
        cls._linear_registry.setdefault(backend_type, {}).setdefault(key, []).append(
            (implementation, when, priority)
        )

        return implementation

    @classmethod
    def register_moe_experts(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        implementation: Optional[Type[QuantizedMoeExpertsBase]] = None,
        *,
        merge_gate_up: bool,
        backend_type: str = "default",
        when: WhenGuard = lambda weight_kwargs, act_kwargs: True,
        priority: int = 0,
    ) -> Callable | Type[QuantizedMoeExpertsBase]:
        """
        Register a new MoeExperts layer.

        Arguments:
            weight_type: Name of the weight quantization format. None for
                non-quantized layer.
            act_type: Name of the activation quantization scheme. None for no
                activation quantization.
            act_kwargs: The act-scheme variant this implementation computes (the
                relaxable act-kwargs subset; see `RELAXABLE_ACT_KWARGS`). An
                implementation serving several variants registers once per
                variant.
            implementation: Implementation class. If None, return a partial function as
                a decorator.
            merge_gate_up: Whether to merge gate and up projection.
            when: Only select this implementation if the `when` function returns
                True. The guard receives the weight and act kwargs of the
                fallback step being tried, so it is also where act-variant
                distinctions live: an implementation that computes one fixed
                act variant (does not route the received act kwargs) rejects
                the other variants here; one that routes them serves every
                variant with a plain availability guard.
                The `when` function receives the request's weight kwargs and the act
                kwargs of the fallback step being tried.
            proiority: When multiple implementations match, the one with the highest
                priority will be selected.
        """
        if implementation is None:
            return functools.partial(
                cls.register_moe_experts,
                weight_type,
                act_type,
                merge_gate_up=merge_gate_up,
                backend_type=backend_type,
                when=when,
                priority=priority,
            )
        if merge_gate_up:
            registry = cls._moe_experts_merged_registry
        else:
            registry = cls._moe_experts_unmerged_registry
        key = (weight_type, act_type)
        registry.setdefault(backend_type, {}).setdefault(key, []).append(
            (implementation, when, priority)
        )

        return implementation

    @classmethod
    def register_absorb_gemm(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        implementation: Optional[Type[QuantizedAbsorbGemmBase]] = None,
        *,
        backend_type: str = "default",
        when: WhenGuard = lambda weight_kwargs, act_kwargs: True,
        priority: int = 0,
    ) -> Callable | Type[QuantizedAbsorbGemmBase]:
        """
        Register a new quantization AbsorbGemm layer.

        Arguments:
            weight_type: Name of the weight quantization format. None for
                non-quantized layer.
            act_type: Name of the activation quantization scheme. None for no
                activation quantization.
            act_kwargs: The act-scheme variant this implementation computes (the
                relaxable act-kwargs subset; see `RELAXABLE_ACT_KWARGS`). An
                implementation serving several variants registers once per
                variant.
            implementation: Implementation class. If None, return a partial function as
                a decorator.
            when: Only select this implementation if the `when` function returns
                True. The guard receives the weight and act kwargs of the
                fallback step being tried, so it is also where act-variant
                distinctions live: an implementation that computes one fixed
                act variant (does not route the received act kwargs) rejects
                the other variants here; one that routes them serves every
                variant with a plain availability guard.
                The `when` function receives the request's weight kwargs and the act
                kwargs of the fallback step being tried.
            proiority: When multiple implementations match, the one with the highest
                priority will be selected.
        """
        if implementation is None:
            return functools.partial(
                cls.register_absorb_gemm,
                weight_type,
                act_type,
                backend_type=backend_type,
                when=when,
                priority=priority,
            )
        key = (weight_type, act_type)
        cls._absorb_gemm_registry.setdefault(backend_type, {}).setdefault(
            key, []
        ).append((implementation, when, priority))

        return implementation
