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
    get_quant_kwargs_from_checkpoint_prefix,
    get_backend_from_checkpoint_prefix,
)
from chitu.checkpoint_prefix import CheckpointPrefix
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
    effective_kwargs: Mapping[str, Any]


_LinearImplEntry = tuple[
    Type[QuantizedLinearBase], Callable[[Mapping[str, Any]], bool], int
]
_MoeExpertsUnmergedImplEntry = tuple[
    Type[QuantizedMoeExpertsUnmerged], Callable[[Mapping[str, Any]], bool], int
]
_MoeExpertsMergedImplEntry = tuple[
    Type[QuantizedMoeExpertsMerged], Callable[[Mapping[str, Any]], bool], int
]
_AbsorbGemmImplEntry = tuple[
    Type[QuantizedAbsorbGemmBase], Callable[[Mapping[str, Any]], bool], int
]


def _display_quant_type(quant_type: str | None) -> str:
    return "none" if quant_type is None else quant_type


# Fallback chains over act types, per weight type. When a rule requests an act type
# that has no available implementation on the current platform, these act types are
# tried in order and the first one with an available implementation wins. "none"
# denotes no activation quantization. Weight types not listed here (legacy atomic
# names, None) have no fallback: the requested act type must be served exactly.
#
# The mxfp4 chain tries an int8-act implementation before an fp8-act one when both
# exist.
_ACT_TYPE_FALLBACK_CHAINS: dict[str, list[str]] = {
    "mxfp4": ["mxfp4", "int8_per_token", "blockfp8", "none"],
    "blockfp4": ["blockfp4", "blockfp8", "none"],
    "blockfp4_merged": ["blockfp4", "blockfp8", "none"],
    "blockfp8": ["blockfp8", "none"],
    "fp8_per_channel": ["fp8_per_token", "none"],
}


def _act_type_chain(weight_type: str | None, act_type: str | None) -> list[QuantTypes]:
    """Resolve the (weight_type, act_type) pairs to try, starting at the request."""
    if weight_type is None:
        if act_type is not None:
            raise ValueError(
                f"act_type {act_type!r} is set but weight_type is null (unquantized)"
            )
        return [(None, None)]
    chain = _ACT_TYPE_FALLBACK_CHAINS.get(weight_type)
    if chain is None:
        return [(weight_type, act_type)]
    act_name = _display_quant_type(act_type)
    if act_name not in chain:
        raise ValueError(
            f"act_type {act_name!r} is not in the fallback chain of weight_type "
            f"{weight_type!r}: {chain}"
        )
    return [
        (weight_type, None if act == "none" else act)
        for act in chain[chain.index(act_name) :]
    ]


def _copy_observed_kwargs(kwargs: Mapping[str, Any]) -> Mapping[str, Any]:
    try:
        return copy.deepcopy(kwargs)
    except Exception:
        return dict(kwargs)


class QuantizationRegistry:
    """
    Registry of available quantization methods and their implementations.
    """

    # NOTE: The inner dict's key is the (weight_type, act_type) pair. `weight_type`
    # is the weight quantization format (`None` = unquantized, a.k.a. "normal");
    # `act_type` is the activation quantization scheme (`None` = none).
    _linear_registry: dict[str, dict[QuantTypes, list[_LinearImplEntry]]] = {}
    _moe_experts_unmerged_registry: dict[
        str, dict[QuantTypes, list[_MoeExpertsUnmergedImplEntry]]
    ] = {}
    _moe_experts_merged_registry: dict[
        str, dict[QuantTypes, list[_MoeExpertsMergedImplEntry]]
    ] = {}
    _absorb_gemm_registry: dict[str, dict[QuantTypes, list[_AbsorbGemmImplEntry]]] = {}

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
    def _select_module_impl(backend_impl, effective_kwargs: Mapping[str, Any]):
        priority: int | float = float("-inf")
        impl: Type | None = None
        availability: dict[Type, bool] = {}
        for impl_, when_, priority_ in backend_impl:
            available = when_(effective_kwargs)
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
        effective_kwargs: Mapping[str, Any],
    ):
        """Walk the act-type fallback chain and select an implementation.

        Returns `(impl, selected_act_type, availability)`. `impl` is None when no
        act type of the chain has an available implementation. `availability` maps
        every impl seen along the chain to whether its `when` guard passed (for the
        selection log).
        """
        registry = cls._get_module_registry(class_type)
        backend_impls = registry.get(backend_type, {})
        availability: dict[Type, bool] = {}
        for pair in _act_type_chain(weight_type, act_type):
            entries = backend_impls.get(pair)
            if not entries:
                continue
            impl, pair_availability = cls._select_module_impl(entries, effective_kwargs)
            availability.update(pair_availability)
            if impl is not None:
                return impl, pair[1], availability
        return None, act_type, availability

    @classmethod
    def _chain_entries(
        cls,
        class_type: str,
        backend_type: str,
        weight_type: str | None,
        act_type: str | None,
    ) -> list[list]:
        """All registry entries along the fallback chain, in chain order."""
        registry = cls._get_module_registry(class_type)
        backend_impls = registry.get(backend_type, {})
        return [
            entries
            for entries in (
                backend_impls.get(pair)
                for pair in _act_type_chain(weight_type, act_type)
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

            selected_impl, selected_act, availability = cls._select_from_chain(
                request.class_type,
                request.backend_type,
                request.weight_type,
                request.act_type,
                request.effective_kwargs,
            )
            if selected_impl is None:
                continue

            # The act column shows the requested act type and, when the fallback
            # chain selected another one, the selected act type.
            act_column = _display_quant_type(request.act_type)
            if selected_act != request.act_type:
                act_column = f"{act_column} -> {_display_quant_type(selected_act)}"
            row = [
                f"{request.class_type}[backend={request.backend_type}, "
                f"weight={_display_quant_type(request.weight_type)}, "
                f"act={act_column}]"
            ]
            for pair_entries in cls._chain_entries(
                request.class_type,
                request.backend_type,
                request.weight_type,
                request.act_type,
            ):
                for impl_, _, _ in pair_entries:
                    if impl_ is selected_impl:
                        marker = "✓"
                    elif availability.get(impl_, False):
                        marker = "·"
                    else:
                        marker = "×"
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
        quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        backend_type: str = "default",
    ) -> Type:
        registry = cls._get_module_registry(class_type)

        if backend_type not in registry:
            raise ValueError(f"Unknown backend impls: {backend_type}")

        # Distinguish an unknown weight type name (typo) from a known type without
        # an implementation on this platform: the former fails here for every
        # backend, the latter only fails the chain walk below.
        known_weight_types = {
            pair[0] for backend_impls in registry.values() for pair in backend_impls
        }
        if weight_type not in known_weight_types:
            raise ValueError(
                f"Unknown weight_type: {weight_type!r}, backend: {backend_type}"
            )

        effective_kwargs = quant_kwargs.get((weight_type, act_type), {})
        cls._observed_module_impl_requests.append(
            _ObservedModuleImplRequest(
                class_type=class_type,
                backend_type=backend_type,
                weight_type=weight_type,
                act_type=act_type,
                effective_kwargs=_copy_observed_kwargs(effective_kwargs),
            )
        )

        impl, selected_act, _ = cls._select_from_chain(
            class_type, backend_type, weight_type, act_type, effective_kwargs
        )
        if impl is None:
            chain = " -> ".join(
                _display_quant_type(act)
                for _, act in _act_type_chain(weight_type, act_type)
            )
            raise ValueError(
                f"No available implementation for weight_type {weight_type!r}, "
                f"act_type {_display_quant_type(act_type)!r} "
                f"(tried act types: {chain}), backend: {backend_type}"
            )

        if weight_type is not None:

            class QuantLayerImpl(impl):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **effective_kwargs, **kwargs)
                    # An explicit constructor argument with the same name as an
                    # injected kwarg is a config conflict and raises above.
                    cls._record_quantization(
                        self, weight_type, selected_act, effective_kwargs
                    )

            impl = QuantLayerImpl

        return impl

    @classmethod
    def get_quantized_linear_class(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        *,
        quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    ) -> Type[QuantizedLinearBase]:
        """
        Get the quantized linear implementation for the specified types.

        Arguments:
            weight_type: Weight quantization format name, or None for unquantized
            act_type: Activation quantization scheme name, or None for no
                activation quantization
            quant_kwargs: Nested mapping for additional arguments for specific
                requested type pairs. E.g.,
                `{("quant_method_x", "quant_method_x"): {"arg1": value1, ...}}`
        Returns:
            The quantized linear class, or None if unquantized
        """

        return cls._get_quantized_class(
            "linear",
            weight_type,
            act_type,
            quant_kwargs=quant_kwargs,
        )

    @classmethod
    def get_quantized_moe_experts_class(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        *,
        merge_gate_up: bool,
        quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    ) -> Type[QuantizedMoeExpertsBase]:
        """
        Get the quantized MoeExperts implementation for the specified types.

        Arguments:
            weight_type: Weight quantization format name, or None for unquantized
            act_type: Activation quantization scheme name, or None for no
                activation quantization
            quant_kwargs: Nested mapping for additional arguments for specific
                requested type pairs. E.g.,
                `{("quant_method_x", "quant_method_x"): {"arg1": value1, ...}}`
            merge_gate_up: Whether to merge gate and up projection.
        Returns:
            The quantized moe class, or None if unquantized
        """

        return cls._get_quantized_class(
            "moe_experts_merged" if merge_gate_up else "moe_experts_unmerged",
            weight_type,
            act_type,
            quant_kwargs=quant_kwargs,
        )

    @classmethod
    def get_quantized_absorb_gemm_class(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        *,
        quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
    ) -> Type[QuantizedAbsorbGemmBase]:
        """
        Get the quantized AbsorbGemm implementation for the specified types.

        Arguments:
            weight_type: Weight quantization format name, or None for unquantized
            act_type: Activation quantization scheme name, or None for no
                activation quantization
            quant_kwargs: Nested mapping for additional arguments for specific
                requested type pairs. E.g.,
                `{("quant_method_x", "quant_method_x"): {"arg1": value1, ...}}`
        Returns:
            The quantized AbsorbGemm class, or None if unquantized
        """

        return cls._get_quantized_class(
            "absorb_gemm",
            weight_type,
            act_type,
            quant_kwargs=quant_kwargs,
        )

    @classmethod
    def _get_quantized_class_from_global_args(
        cls,
        class_type: str,
        *,
        quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        checkpoint_prefix: str | CheckpointPrefix = "",
    ) -> Type:
        weight_type, act_type = get_quant_types_from_checkpoint_prefix(
            checkpoint_prefix
        )
        if weight_type is not None:
            kwargs_of_pair_from_user = quant_kwargs.get((weight_type, act_type), {})
        else:
            kwargs_of_pair_from_user = {}
        kwargs_of_pair_from_rules = get_quant_kwargs_from_checkpoint_prefix(
            checkpoint_prefix
        )
        joined_kwargs_of_pair = {
            **kwargs_of_pair_from_rules,
            **kwargs_of_pair_from_user,
        }
        joined_quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]]
        if weight_type is not None:
            joined_quant_kwargs = {(weight_type, act_type): joined_kwargs_of_pair}
        else:
            joined_quant_kwargs = {}
        return cls._get_quantized_class(
            class_type,
            weight_type,
            act_type,
            quant_kwargs=joined_quant_kwargs,
            backend_type=get_backend_from_checkpoint_prefix(checkpoint_prefix),
        )

    @classmethod
    def get_quantized_linear_class_from_global_args(
        cls,
        *,
        quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        checkpoint_prefix: str | CheckpointPrefix = "",
    ) -> Type[QuantizedLinearBase]:
        return cls._get_quantized_class_from_global_args(
            "linear",
            quant_kwargs=quant_kwargs,
            checkpoint_prefix=checkpoint_prefix,
        )

    @classmethod
    def get_quantized_moe_experts_class_from_global_args(
        cls,
        *,
        merge_gate_up: bool,
        quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        checkpoint_prefix: str | CheckpointPrefix = "",
    ) -> Type[QuantizedMoeExpertsBase]:
        return cls._get_quantized_class_from_global_args(
            "moe_experts_merged" if merge_gate_up else "moe_experts_unmerged",
            quant_kwargs=quant_kwargs,
            checkpoint_prefix=checkpoint_prefix,
        )

    @classmethod
    def get_quantized_absorb_gemm_class_from_global_args(
        cls,
        *,
        quant_kwargs: Mapping[QuantTypes, Mapping[str, Any]] = {},
        checkpoint_prefix: str | CheckpointPrefix = "",
    ) -> Type[QuantizedAbsorbGemmBase]:
        return cls._get_quantized_class_from_global_args(
            "absorb_gemm",
            quant_kwargs=quant_kwargs,
            checkpoint_prefix=checkpoint_prefix,
        )

    @classmethod
    def register_linear(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        implementation: Optional[Type[QuantizedLinearBase]] = None,
        *,
        backend_type: str = "default",
        when: Callable[[Mapping[str, Any]], bool] = lambda _: True,
        priority: int = 0,
    ) -> Callable | Type[QuantizedLinearBase]:
        """
        Register a new quantization Linear layer.

        Arguments:
            weight_type: Name of the weight quantization format. None for
                non-quantized layer.
            act_type: Name of the activation quantization scheme. None for no
                activation quantization.
            implementation: Implementation class. If None, return a partial function as
                a decorator.
            when: Only select this implementation if the `when` function returns True.
                The `when` function accepts the kwargs passed to the model as its only
                argument.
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
        cls._record_act_type(implementation, act_type)
        cls._linear_registry.setdefault(backend_type, {}).setdefault(
            (weight_type, act_type), []
        ).append((implementation, when, priority))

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
        when: Callable[[Mapping[str, Any]], bool] = lambda _: True,
        priority: int = 0,
    ) -> Callable | Type[QuantizedMoeExpertsBase]:
        """
        Register a new MoeExperts layer.

        Arguments:
            weight_type: Name of the weight quantization format. None for
                non-quantized layer.
            act_type: Name of the activation quantization scheme. None for no
                activation quantization.
            implementation: Implementation class. If None, return a partial function as
                a decorator.
            merge_gate_up: Whether to merge gate and up projection.
            when: Only select this implementation if the `when` function returns True.
                The `when` function accepts the kwargs passed to the model as its only
                argument.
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
        cls._record_act_type(implementation, act_type)
        registry.setdefault(backend_type, {}).setdefault(
            (weight_type, act_type), []
        ).append((implementation, when, priority))

        return implementation

    @classmethod
    def register_absorb_gemm(
        cls,
        weight_type: Optional[str],
        act_type: Optional[str] = None,
        implementation: Optional[Type[QuantizedAbsorbGemmBase]] = None,
        *,
        backend_type: str = "default",
        when: Callable[[Mapping[str, Any]], bool] = lambda _: True,
        priority: int = 0,
    ) -> Callable | Type[QuantizedAbsorbGemmBase]:
        """
        Register a new quantization AbsorbGemm layer.

        Arguments:
            weight_type: Name of the weight quantization format. None for
                non-quantized layer.
            act_type: Name of the activation quantization scheme. None for no
                activation quantization.
            implementation: Implementation class. If None, return a partial function as
                a decorator.
            when: Only select this implementation if the `when` function returns True.
                The `when` function accepts the kwargs passed to the model as its only
                argument.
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
        cls._record_act_type(implementation, act_type)
        cls._absorb_gemm_registry.setdefault(backend_type, {}).setdefault(
            (weight_type, act_type), []
        ).append((implementation, when, priority))

        return implementation
