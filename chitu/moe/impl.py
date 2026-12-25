# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Optional, Sequence
from typing_extensions import override

import torch

from chitu.lazy import eval_lazy
from chitu.task_type import TaskType
from chitu.utils import ceil_div
from chitu.scale_format import ActScaleFormat
from chitu.moe.token_dispatchers import (
    MoETokenDispatcher,
    MoEAllGatherTokenDispatcher,
    MoECPETPTokenDispatcher,
    MoENpuAllToAllTokenDispatcher,
    MoENpuDistributeTokenDispatcher,
)
from chitu.moe.token_dispatchers.dp_etp_varlen_dispatcher import (
    MoEDPETPVarlenTokenDispatcher,
)
from chitu.moe.load_balancer import (
    MoESlotCntLoadBalancer,
    init_moe_load_balancer,
    register_moe_weight_accessor,
)
from chitu.moe.batched_expert_result import BatchedExpertResult
from chitu.moe.batched_routed_activation import BatchedRoutedActivation
from chitu.cp_utils import get_cp_context
from chitu.device_type import is_ascend_910b, is_hygon
from chitu.distributed.parallel_state import (
    get_tp_group,
    get_dp_group,
    get_etp_group,
    get_ep_group,
)
from chitu.distributed.comm_group import CommGroup

from chitu.optdep import deep_ep, deep_gemm, torch_npu

logger = logging.getLogger(__name__)

if deep_ep:
    from .token_dispatchers import MoELowLatencyTokenDispatcher
    from .token_dispatchers import MoENormalTokenDispatcher


MOE_IMPL_INSTANCE: Optional["MoEImplBase"] = None


def _is_hygon_dp_etp_varlen_layout(
    tp_group: CommGroup,
    dp_group: CommGroup,
    etp_group: CommGroup,
    ep_group: CommGroup,
) -> bool:
    return (
        tp_group.group_size == 1
        and ep_group.group_size == 1
        and dp_group.group_size == 8
        and etp_group.group_size == 8
        and dp_group.rank_list == etp_group.rank_list
        and dp_group.rank_in_group == etp_group.rank_in_group
    )


def _is_dp_etp_dispatch_required(
    tp_group: CommGroup,
    dp_group: CommGroup,
    etp_group: CommGroup,
    ep_group: CommGroup,
) -> bool:
    """Whether MoE needs an explicit DP <-> ETP token redistribution path."""

    return (
        ep_group.group_size == 1
        and dp_group.group_size > 1
        and etp_group.group_size > 1
    )


def _compute_dp_etp_global_capacity(
    max_batch_size: int,
    dp_size: int,
    pp_size: int,
    pp_micro_batch_size_decode,
    cache_type: Optional[str] = None,
) -> int:
    """Bound the tokens in one PP microstep across the whole DP group."""

    max_batch_size = int(max_batch_size)
    dp_size = int(dp_size)
    pp_size = int(pp_size)
    if max_batch_size <= 0 or dp_size <= 0 or pp_size <= 0:
        raise ValueError(
            "max_batch_size, dp_size and pp_size must all be positive, got "
            f"{max_batch_size}, {dp_size}, {pp_size}"
        )
    if pp_size == 1:
        return max_batch_size

    decode_limit = str(pp_micro_batch_size_decode).strip().lower()
    if str(cache_type).strip().lower() == "skew":
        # SkewScheduler ignores pp_micro_batch_size_decode and always splits
        # each DP rank's full request capacity across the PP slots.
        decode_limit = "max"
    if decode_limit in ("auto", "max"):
        quotient, remainder = divmod(max_batch_size, dp_size)
        local_batch_capacities = [
            quotient + int(rank < remainder) for rank in range(dp_size)
        ]
        return sum(ceil_div(capacity, pp_size) for capacity in local_batch_capacities)

    if not decode_limit.isdigit() or int(decode_limit) <= 0:
        raise ValueError(
            "scheduler.pp_config.pp_micro_batch_size_decode must be max or a "
            f"positive integer, got {pp_micro_batch_size_decode!r}"
        )
    return min(max_batch_size, dp_size * int(decode_limit))


def init_moe_impl(args) -> None:
    """Create the global MoE implementation singleton.

    Picks between ``MoEImplEP`` (expert-parallel, requires ``ep_size > 1``) and
    ``MoEImplNoEP`` (all experts replicated on every rank).  The choice is
    driven by ``args.infer.ep_size``.  The instance is stored in the module-level
    ``MOE_IMPL_INSTANCE`` singleton and retrieved by ``get_moe_impl()``.
    """
    global MOE_IMPL_INSTANCE
    assert MOE_IMPL_INSTANCE is None, "moe impl already initialized"

    n_routed_experts = getattr(args.models, "n_routed_experts", None) or getattr(
        args.models, "num_experts", None
    )
    if n_routed_experts is None:
        raise ValueError(
            "n_routed_experts or num_experts must be specified in model args"
        )
    n_activated_experts = getattr(args.models, "n_activated_experts", None) or getattr(
        args.models, "num_experts_per_tok", None
    )
    if n_activated_experts is None:
        raise ValueError(
            "n_activated_experts or num_experts_per_tok must be specified in model args"
        )
    if args.infer.fuse_shared_experts:
        n_fused_shared_experts = getattr(args.models, "n_shared_experts", None)
        if n_fused_shared_experts is None:
            raise ValueError("n_shared_experts must be specified in model args")
    else:
        n_fused_shared_experts = 0
    if args.infer.ep_size > 1:
        n_layers = getattr(args.models, "n_layers", None) or getattr(
            args.models, "num_hidden_layers", None
        )
        if n_layers is None:
            raise ValueError(
                "n_layers or num_hidden_layers must be specified in model args"
            )
        if int(args.infer.mtp_size) > 1:
            n_layers += 1

        # CP→DP mapping: when pcp_size > 1, MoE treats the CP domain as DP domain.
        # Pass cp_group as dp_group so MoE allgather dispatcher operates across all CP ranks.
        # BUT only for prefill — in decode, all ranks hold the full batch (no CP split),
        # so the decode dispatcher must NOT allgather.
        cp_context = get_cp_context()
        dp_group_for_moe_prefill = cp_context.cp_group if cp_context.is_active else None
        dp_group_for_moe_decode = (
            get_dp_group() if cp_context.is_active else None
        )  # size=1, no allgather
        effective_dp_size = args.infer.dp_size

        # MoEImplEP is constructed once for the whole model. For latent-MoE models
        # (Kimi-K3) the dispatched tokens live in the routed experts' hidden space,
        # so size the dispatcher buffers with that dim; hidden_dim is only used for
        # buffer allocation (the dispatchers are activation-dim agnostic).
        moe_dispatch_hidden_dim = (
            getattr(args.models, "routed_expert_hidden_size", None) or args.models.dim
        )

        MOE_IMPL_INSTANCE = MoEImplEP(
            n_layers=n_layers,
            n_dense_layers=(
                args.models.n_dense_layers
                if hasattr(args.models, "n_dense_layers")
                else 0
            ),
            hidden_dim=moe_dispatch_hidden_dim,
            max_bs_per_dp_rank=ceil_div(
                args.infer.max_batch_size * args.infer.mtp_size, effective_dp_size
            ),
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            n_fused_shared_experts=n_fused_shared_experts,
            n_global_experts_slots=args.infer.num_experts_slots,
            prefill_token_dispatcher_impl=args.infer.moe.prefill_token_dispatcher,
            decode_token_dispatcher_impl=args.infer.moe.decode_token_dispatcher,
            use_cuda_graph=args.infer.use_cuda_graph,
            dp_group=dp_group_for_moe_prefill,
            decode_dp_group=dp_group_for_moe_decode,
            expert_stats_path=getattr(args.infer, "expert_stats_path", None),
            moe_lb_trigger=args.infer.moe_lb_trigger,
            moe_lb_threshold=args.infer.moe_lb_threshold,
        )
    else:
        dp_etp_global_capacity = None
        dp_etp_required_staging_bytes = None
        tp_group = get_tp_group()
        dp_group = get_dp_group()
        etp_group = get_etp_group()
        ep_group = get_ep_group()
        dp_etp_dispatch_required = _is_dp_etp_dispatch_required(
            tp_group, dp_group, etp_group, ep_group
        )
        dp_etp_layout_candidate = _is_hygon_dp_etp_varlen_layout(
            tp_group, dp_group, etp_group, ep_group
        )
        if (
            dp_etp_layout_candidate
            and is_hygon()
            and args.float_16bit_variant == "bfloat16"
            and int(args.infer.mtp_size) == 1
        ):
            scheduler = args.scheduler
            pp_config = scheduler.pp_config
            decode_limit = pp_config.pp_micro_batch_size_decode
            dp_etp_global_capacity = _compute_dp_etp_global_capacity(
                args.infer.max_batch_size,
                args.infer.dp_size,
                args.infer.pp_size,
                decode_limit,
                args.infer.cache_type,
            )
            hidden_dim = getattr(args.models, "dim", None) or getattr(
                args.models, "hidden_size", None
            )
            packed_width = (
                None
                if hidden_dim is None
                else int(hidden_dim) + 3 * int(n_activated_experts)
            )
            if packed_width is None or packed_width % 8 != 0:
                raise ValueError(
                    "Hygon DP8+ETP8 variable-length dispatch requires a known "
                    "hidden dimension and a 16-byte-aligned packed row, got "
                    f"hidden_dim={hidden_dim}, topk={n_activated_experts}"
                )
            dp_etp_required_staging_bytes = dp_etp_global_capacity * packed_width * 2
        n_dense_layers = int(getattr(args.models, "n_dense_layers", 0))
        if dp_etp_dispatch_required:
            MOE_IMPL_INSTANCE = MoEImplDPETP(
                n_routed_experts=n_routed_experts,
                n_activated_experts=n_activated_experts,
                n_fused_shared_experts=n_fused_shared_experts,
                n_dense_layers=n_dense_layers,
                dp_etp_global_capacity=dp_etp_global_capacity,
                dp_etp_required_staging_bytes=dp_etp_required_staging_bytes,
                tp_group=tp_group,
                dp_group=dp_group,
                etp_group=etp_group,
                ep_group=ep_group,
            )
        else:
            MOE_IMPL_INSTANCE = MoEImplNoEP(
                n_routed_experts=n_routed_experts,
                n_activated_experts=n_activated_experts,
                n_fused_shared_experts=n_fused_shared_experts,
                n_dense_layers=n_dense_layers,
                tp_group=tp_group,
                dp_group=dp_group,
                etp_group=etp_group,
                ep_group=ep_group,
            )


def get_moe_impl() -> Optional["MoEImplBase"]:
    """Get singleton MoEImpl instance."""
    return MOE_IMPL_INSTANCE


class MoEImplBase:
    """
    Base class for Mixture-of-Experts dispatching implementations.
    """

    def __init__(
        self,
        n_routed_experts: int,
        n_activated_experts: int,
        n_fused_shared_experts: int,
        *,
        tp_group: Optional[CommGroup] = None,
        dp_group: Optional[CommGroup] = None,
        etp_group: Optional[CommGroup] = None,
        ep_group: Optional[CommGroup] = None,
    ):
        self.n_routed_experts = n_routed_experts
        self.n_activated_experts = n_activated_experts
        self.n_fused_shared_experts = n_fused_shared_experts
        self.n_experts = self.n_routed_experts + self.n_fused_shared_experts

        if tp_group is None:
            tp_group = get_tp_group()
        self.tp_group = tp_group
        self.tp_size = tp_group.group_size
        if dp_group is None:
            dp_group = get_dp_group()
        self.dp_group = dp_group
        self.dp_size = dp_group.group_size
        if etp_group is None:
            etp_group = get_etp_group()
        self.etp_group = etp_group
        self.etp_size = etp_group.group_size
        if ep_group is None:
            ep_group = get_ep_group()
        self.ep_group = ep_group
        self.ep_size = ep_group.group_size

        self.task_type: Optional[TaskType] = None
        self.load_balancer = {}

    def prepare(
        self,
        task_type: TaskType,
        num_tokens: int,
    ) -> None:
        self.task_type = task_type

    def need_token_dispatch(self) -> bool:
        return False

    def get_expert_mapping(self, layer_id: int):
        raise NotImplementedError()

    def enter_moe(
        self,
        x: BatchedRoutedActivation,
        topk_weights: torch.Tensor,
        *,
        may_fuse_quant: Optional[str] = None,
        may_fuse_quant_act_kwargs: dict = {},
        may_fuse_quant_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32,
        layer_id: Optional[int] = None,
    ) -> tuple[BatchedRoutedActivation, Optional[torch.Tensor]]:
        raise NotImplementedError()

    def enter_moe_dispatch_streaming(
        self,
        x: BatchedRoutedActivation,
        topk_weights: torch.Tensor,
        *,
        may_fuse_quant: Optional[str] = None,
        may_fuse_quant_act_kwargs: dict = {},
        may_fuse_quant_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32,
        layer_id: Optional[int] = None,
    ) -> tuple[
        BatchedRoutedActivation, Optional[torch.Tensor], Optional[torch.cuda.Stream]
    ]:
        raise NotImplementedError()

    def exit_moe_prefer_before_local_sum(self) -> bool:
        raise NotImplementedError()

    def exit_moe_before_local_sum(
        self, expert_result: BatchedExpertResult
    ) -> torch.Tensor:
        raise NotImplementedError()

    def exit_moe_after_local_sum(
        self, local_sum_result: torch.Tensor, *, maybe_inplace: bool = True
    ) -> torch.Tensor:
        raise NotImplementedError()

    def exit_moe_reduce_rank_lists(self) -> Optional[Sequence[Sequence[int]]]:
        raise NotImplementedError()


class MoEImplEP(MoEImplBase):
    """MoEImplNoEP is a MoE implementation with EP."""

    def __init__(
        self,
        *,
        n_layers: int,
        n_dense_layers: int,
        hidden_dim: int,
        max_bs_per_dp_rank: int,
        n_routed_experts: int,
        n_activated_experts: int,
        n_fused_shared_experts: int,
        tp_group: Optional[CommGroup] = None,
        dp_group: Optional[CommGroup] = None,
        decode_dp_group: Optional[CommGroup] = None,
        etp_group: Optional[CommGroup] = None,
        ep_group: Optional[CommGroup] = None,
        n_global_experts_slots: Optional[int] = None,
        prefill_token_dispatcher_impl: str = "auto",
        decode_token_dispatcher_impl: str = "auto",
        use_cuda_graph: bool = True,
        expert_stats_path: Optional[str] = None,
        moe_lb_trigger: int = -1,
        moe_lb_threshold: float = 3.0,
    ):
        super().__init__(
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            n_fused_shared_experts=n_fused_shared_experts,
            tp_group=tp_group,
            dp_group=dp_group,
            etp_group=etp_group,
            ep_group=ep_group,
        )

        self.n_layers = n_layers
        self.n_dense_layers = n_dense_layers
        self.hidden_dim = hidden_dim
        self.max_bs_per_dp_rank = max_bs_per_dp_rank
        self.decode_dp_group = decode_dp_group

        self.task_type: Optional[TaskType] = None

        self.prefill_token_dispatcher_impl = prefill_token_dispatcher_impl
        self.decode_token_dispatcher_impl = decode_token_dispatcher_impl
        self.use_cuda_graph = use_cuda_graph
        self.moe_layer_id_list = list(range(self.n_dense_layers, self.n_layers))

        if n_global_experts_slots is None:
            n_global_experts_slots = (
                ceil_div(self.n_experts, self.ep_size) * self.ep_size
            )
        self.n_global_experts_slots = n_global_experts_slots
        self._init_token_dispatcher()
        self._init_load_balancer(expert_stats_path)

        if self.n_experts > 1:
            init_moe_load_balancer(
                ep_group=self.ep_group,
                num_layers=n_layers,
                num_experts=self.n_experts,
                slot_nums=n_global_experts_slots,
                enable=True,
                moe_lb_trigger=moe_lb_trigger,
                moe_lb_threshold=moe_lb_threshold,
            )
            try:
                from chitu.backend import Backend

                accessor = None
                if hasattr(Backend, "get_moe_weight_accessor"):
                    accessor = Backend.get_moe_weight_accessor()
                elif hasattr(Backend, "moe_weight_accessor"):
                    accessor = getattr(Backend, "moe_weight_accessor", None)
                if accessor is not None:
                    register_moe_weight_accessor(accessor, self.ep_group)
            except Exception:
                # LB is enabled but its weight accessor cannot be registered —
                # weight migration would silently fail (corrupting experts).
                # Re-raise so model construction crashes via the unified protocol.
                logger.exception(
                    "[MoE] failed to register weight accessor with load balancer"
                )
                raise

    def _init_token_dispatcher(self):
        # impl selection
        if self.prefill_token_dispatcher_impl == "auto":
            if (
                self.dp_size > 1
                and (self.etp_size == 1 or self.etp_size == self.tp_size)
                and deep_ep
            ):
                self.prefill_token_dispatcher_impl = "deepep-nl"
            elif self.dp_size > 1 and self.etp_size == 1 and torch_npu:
                self.prefill_token_dispatcher_impl = "npu_all_to_all"
            else:
                self.prefill_token_dispatcher_impl = "allgather"

        if self.decode_token_dispatcher_impl == "auto":
            if (
                self.dp_size > 1
                and (self.etp_size == 1 or self.etp_size == self.tp_size)
                and deep_ep
            ):
                self.decode_token_dispatcher_impl = "deepep-ll"
            elif (
                self.dp_size > 1
                and self.etp_size == 1
                and torch_npu
                and not (is_ascend_910b() and self.tp_size > 1)
            ):
                self.decode_token_dispatcher_impl = "npu_distribute"
            elif self.dp_size > 1 and self.etp_size == 1 and torch_npu:
                self.decode_token_dispatcher_impl = "npu_all_to_all"
            else:
                self.decode_token_dispatcher_impl = "allgather"

        # impl initialization
        if self.prefill_token_dispatcher_impl == "deepep-nl":
            self.prefill_token_dispatcher = MoENormalTokenDispatcher(
                self.n_global_experts_slots,
                self.hidden_dim,
                self.max_bs_per_dp_rank,
                mode=(
                    "auto"
                    if self.decode_token_dispatcher_impl == "deepep-ll"
                    else "deepep-normal"
                ),
                tp_group=self.tp_group,
                dp_group=self.dp_group,
                etp_group=self.etp_group,
                ep_group=self.ep_group,
            )
        elif self.prefill_token_dispatcher_impl == "npu_all_to_all":
            self.prefill_token_dispatcher = MoENpuAllToAllTokenDispatcher(
                self.n_global_experts_slots,
                tp_group=self.tp_group,
                dp_group=self.dp_group,
                etp_group=self.etp_group,
                ep_group=self.ep_group,
            )
        elif self.prefill_token_dispatcher_impl == "allgather":
            self.prefill_token_dispatcher = MoEAllGatherTokenDispatcher(
                self.n_global_experts_slots,
                use_cuda_graph=False,
                tp_group=self.tp_group,
                dp_group=self.dp_group,
                etp_group=self.etp_group,
                ep_group=self.ep_group,
            )
        else:
            raise ValueError(
                f"Invalid prefill token dispatcher: {self.prefill_token_dispatcher_impl}"
            )

        if self.decode_token_dispatcher_impl == "deepep-ll":
            self.decode_token_dispatcher = MoELowLatencyTokenDispatcher(
                self.n_global_experts_slots,
                self.hidden_dim,
                self.max_bs_per_dp_rank,
                tp_group=self.tp_group,
                dp_group=self.dp_group,
                etp_group=self.etp_group,
                ep_group=self.ep_group,
                moe_layer_id_list=self.moe_layer_id_list,
            )
        elif self.decode_token_dispatcher_impl == "npu_all_to_all":
            self.decode_token_dispatcher = MoENpuAllToAllTokenDispatcher(
                self.n_global_experts_slots,
                tp_group=self.tp_group,
                dp_group=self.dp_group,
                etp_group=self.etp_group,
                ep_group=self.ep_group,
            )
        elif self.decode_token_dispatcher_impl == "npu_distribute":
            self.decode_token_dispatcher = MoENpuDistributeTokenDispatcher(
                self.n_global_experts_slots,
                tp_group=self.tp_group,
                dp_group=self.dp_group,
                etp_group=self.etp_group,
                ep_group=self.ep_group,
            )
        elif self.decode_token_dispatcher_impl == "allgather":
            decode_dp = (
                self.decode_dp_group
                if self.decode_dp_group is not None
                else self.dp_group
            )
            self.decode_token_dispatcher = MoEAllGatherTokenDispatcher(
                self.n_global_experts_slots,
                use_cuda_graph=self.use_cuda_graph,
                tp_group=self.tp_group,
                dp_group=decode_dp,
                etp_group=self.etp_group,
                ep_group=self.ep_group,
            )
        else:
            raise ValueError(
                f"Invalid decode token dispatcher: {self.decode_token_dispatcher_impl}"
            )

    def _get_current_token_dispatcher(self) -> MoETokenDispatcher:
        assert self.task_type is not None
        if self.task_type == TaskType.Prefill:
            return self.prefill_token_dispatcher
        elif self.task_type == TaskType.Decode:
            return self.decode_token_dispatcher
        else:
            raise ValueError(f"Invalid task type: {self.task_type}")

    @override
    def prepare(
        self,
        task_type: TaskType,
        num_tokens: int,
    ) -> None:
        super().prepare(task_type, num_tokens)
        self._get_current_token_dispatcher().prepare(num_tokens)

    @override
    def need_token_dispatch(self) -> bool:
        return self.ep_size > 1

    @override
    def enter_moe(
        self,
        x: BatchedRoutedActivation,
        topk_weights: torch.Tensor,
        *,
        may_fuse_quant: Optional[str] = None,
        may_fuse_quant_act_kwargs: dict = {},
        may_fuse_quant_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32,
        layer_id: Optional[int] = None,
    ) -> tuple[BatchedRoutedActivation, Optional[torch.Tensor]]:
        return self._get_current_token_dispatcher().enter_moe(
            x,
            topk_weights,
            may_fuse_quant=may_fuse_quant,
            may_fuse_quant_act_kwargs=may_fuse_quant_act_kwargs,
            may_fuse_quant_scale_format=may_fuse_quant_scale_format,
            layer_id=layer_id,
        )

    @override
    def enter_moe_dispatch_streaming(
        self,
        x: BatchedRoutedActivation,
        topk_weights: torch.Tensor,
        *,
        may_fuse_quant: Optional[str] = None,
        may_fuse_quant_act_kwargs: dict = {},
        may_fuse_quant_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32,
        layer_id: Optional[int] = None,
    ) -> tuple[
        BatchedRoutedActivation, Optional[torch.Tensor], Optional[torch.cuda.Stream]
    ]:
        return self._get_current_token_dispatcher().enter_moe_dispatch_streaming(
            x,
            topk_weights,
            may_fuse_quant=may_fuse_quant,
            may_fuse_quant_act_kwargs=may_fuse_quant_act_kwargs,
            may_fuse_quant_scale_format=may_fuse_quant_scale_format,
            layer_id=layer_id,
        )

    @override
    def exit_moe_prefer_before_local_sum(self) -> bool:
        return self._get_current_token_dispatcher().exit_moe_prefer_before_local_sum()

    @override
    def exit_moe_before_local_sum(
        self, expert_result: BatchedExpertResult
    ) -> torch.Tensor:
        return self._get_current_token_dispatcher().exit_moe_before_local_sum(
            expert_result
        )

    @override
    def exit_moe_after_local_sum(
        self, local_sum_result: torch.Tensor, *, maybe_inplace: bool = True
    ) -> torch.Tensor:
        return self._get_current_token_dispatcher().exit_moe_after_local_sum(
            local_sum_result, maybe_inplace=maybe_inplace
        )

    @override
    def exit_moe_reduce_rank_lists(self):
        return self._get_current_token_dispatcher().exit_moe_reduce_rank_lists()

    def _load_expert_stats(self, file_path):
        expert_stats = torch.load(file_path)
        assert expert_stats.shape == (self.n_layers, self.n_experts)
        return expert_stats

    def _init_load_balancer(self, expert_stats_path: Optional[str] = None):
        if expert_stats_path is not None:
            expert_stats = self._load_expert_stats(expert_stats_path)
        else:
            expert_stats = [None for _ in range(self.n_layers)]

        self.load_balancer = {}
        for layer_id in self.moe_layer_id_list:
            cur_load_balancer = MoESlotCntLoadBalancer(
                self.n_experts,
                self.n_global_experts_slots,
                dp_size=self.dp_size,
                ep_size=self.ep_size,
            )
            cur_load_balancer.update_expert_mapping(
                self.n_routed_experts,
                self.n_activated_experts,
                self.n_fused_shared_experts,
                expert_stats=expert_stats[layer_id],
            )
            self.load_balancer[layer_id] = cur_load_balancer

    @override
    def get_expert_mapping(self, layer_id: int):
        return self.load_balancer[layer_id].get_expert_mapping(
            self.dp_group.rank_in_group
        )


class MoEImplNoEP(MoEImplBase):
    """MoEImplNoEP is a MoE implementation without EP."""

    def __init__(
        self,
        n_routed_experts: int,
        n_activated_experts: int,
        n_fused_shared_experts: int,
        n_dense_layers: int = 0,
        *,
        tp_group: Optional[CommGroup] = None,
        dp_group: Optional[CommGroup] = None,
        etp_group: Optional[CommGroup] = None,
        ep_group: Optional[CommGroup] = None,
    ):
        super().__init__(
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            n_fused_shared_experts=n_fused_shared_experts,
            tp_group=tp_group,
            dp_group=dp_group,
            etp_group=etp_group,
            ep_group=ep_group,
        )

        assert self.ep_size == 1
        self.n_dense_layers = int(n_dense_layers)
        self.cp_etp_dispatcher = None
        self.cp_etp_unsupported_reason = None
        self._init_cp_etp_dispatcher()

    def _init_cp_etp_dispatcher(self) -> None:
        cp_context = get_cp_context()
        cp_group = cp_context.cp_group
        unsupported_reason = None
        if not cp_context.is_active:
            unsupported_reason = "CP context is not active"
        elif self.tp_size != 1:
            unsupported_reason = f"tp_size must be 1, got {self.tp_size}"
        elif self.dp_size != 1:
            unsupported_reason = f"dp_size must be 1, got {self.dp_size}"
        elif self.etp_size != cp_context.pcp_size:
            unsupported_reason = (
                f"etp_size({self.etp_size}) must equal pcp_size({cp_context.pcp_size})"
            )
        elif cp_group is None:
            unsupported_reason = "CP group is unavailable"
        elif cp_group.rank_list != self.etp_group.rank_list:
            unsupported_reason = "CP group and ETP group rank lists differ"
        elif cp_group.rank_in_group != self.etp_group.rank_in_group:
            unsupported_reason = "CP group and ETP group rank positions differ"

        if unsupported_reason is not None:
            self.cp_etp_unsupported_reason = unsupported_reason
            return

        assert cp_group is not None
        self.cp_etp_dispatcher = MoECPETPTokenDispatcher(
            self.n_experts,
            cp_group=cp_group,
            tp_group=self.tp_group,
            dp_group=self.dp_group,
            etp_group=self.etp_group,
            ep_group=self.ep_group,
        )

    @override
    def prepare(
        self,
        task_type: TaskType,
        num_tokens: int,
    ) -> None:
        super().prepare(task_type, num_tokens)
        enabled = (
            task_type == TaskType.Prefill
            and get_cp_context().step_active
            and self.etp_size > 1
        )
        if enabled and self.cp_etp_dispatcher is None:
            raise ValueError(
                "CP+ETP MoE dispatcher requested but unavailable: "
                f"{self.cp_etp_unsupported_reason}"
            )
        if self.cp_etp_dispatcher is not None:
            self.cp_etp_dispatcher.prepare(num_tokens, enabled=enabled)

    def _get_active_no_ep_dispatcher(self):
        if (
            self.cp_etp_dispatcher is not None
            and self.cp_etp_dispatcher.enabled_for_step
        ):
            return self.cp_etp_dispatcher
        return None

    @override
    def need_token_dispatch(self) -> bool:
        return self._get_active_no_ep_dispatcher() is not None

    @override
    def enter_moe(
        self,
        x: BatchedRoutedActivation,
        topk_weights: torch.Tensor,
        *,
        may_fuse_quant: Optional[str] = None,
        may_fuse_quant_act_kwargs: dict = {},
        may_fuse_quant_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32,
        layer_id: Optional[int] = None,
    ) -> tuple[BatchedRoutedActivation, Optional[torch.Tensor]]:
        dispatcher = self._get_active_no_ep_dispatcher()
        if dispatcher is not None:
            return dispatcher.enter_moe(
                x,
                topk_weights,
                may_fuse_quant=may_fuse_quant,
                may_fuse_quant_act_kwargs=may_fuse_quant_act_kwargs,
                may_fuse_quant_scale_format=may_fuse_quant_scale_format,
                layer_id=layer_id,
            )
        return x, topk_weights

    @override
    def enter_moe_dispatch_streaming(
        self,
        x: BatchedRoutedActivation,
        topk_weights: torch.Tensor,
        *,
        may_fuse_quant: Optional[str] = None,
        may_fuse_quant_act_kwargs: dict = {},
        may_fuse_quant_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32,
        layer_id: Optional[int] = None,
    ) -> tuple[
        BatchedRoutedActivation, Optional[torch.Tensor], Optional[torch.cuda.Stream]
    ]:
        dispatcher = self._get_active_no_ep_dispatcher()
        if dispatcher is not None:
            return dispatcher.enter_moe_dispatch_streaming(
                x,
                topk_weights,
                may_fuse_quant=may_fuse_quant,
                may_fuse_quant_act_kwargs=may_fuse_quant_act_kwargs,
                may_fuse_quant_scale_format=may_fuse_quant_scale_format,
                layer_id=layer_id,
            )
        return x, topk_weights, None

    @override
    def exit_moe_prefer_before_local_sum(self) -> bool:
        return False

    @override
    def exit_moe_after_local_sum(
        self, local_sum_result: torch.Tensor, *, maybe_inplace: bool = True
    ) -> torch.Tensor:
        dispatcher = self._get_active_no_ep_dispatcher()
        if dispatcher is not None:
            return dispatcher.exit_moe_after_local_sum(
                local_sum_result, maybe_inplace=maybe_inplace
            )
        if self.etp_size > 1:
            local_sum_result = eval_lazy(local_sum_result)
            local_sum_result = self.etp_group.all_reduce(
                local_sum_result, maybe_inplace=maybe_inplace
            )
        return local_sum_result

    @override
    def exit_moe_reduce_rank_lists(self) -> Optional[Sequence[Sequence[int]]]:
        return self.etp_group.rank_lists


class MoEImplDPETP(MoEImplBase):
    """MoE implementation for the Hygon DP <-> ETP decode dispatcher."""

    def __init__(
        self,
        n_routed_experts: int,
        n_activated_experts: int,
        n_fused_shared_experts: int,
        n_dense_layers: int = 0,
        dp_etp_global_capacity: Optional[int] = None,
        dp_etp_required_staging_bytes: Optional[int] = None,
        *,
        tp_group: Optional[CommGroup] = None,
        dp_group: Optional[CommGroup] = None,
        etp_group: Optional[CommGroup] = None,
        ep_group: Optional[CommGroup] = None,
    ):
        super().__init__(
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            n_fused_shared_experts=n_fused_shared_experts,
            tp_group=tp_group,
            dp_group=dp_group,
            etp_group=etp_group,
            ep_group=ep_group,
        )

        assert self.ep_size == 1
        self.n_dense_layers = int(n_dense_layers)
        self.dp_etp_dispatcher = None
        self.dp_etp_unsupported_reason = None
        if not _is_dp_etp_dispatch_required(
            self.tp_group, self.dp_group, self.etp_group, self.ep_group
        ):
            raise ValueError(
                "MoEImplDPETP requires DP+ETP dispatch, got "
                f"DP={self.dp_size}, ETP={self.etp_size}, EP={self.ep_size}"
            )
        self._init_dp_etp_dispatcher(
            dp_etp_global_capacity, dp_etp_required_staging_bytes
        )
        if self.dp_etp_dispatcher is None:
            raise NotImplementedError(
                "DP+ETP MoE dispatch requires Hygon variable-length custom "
                "AG/RS, but it is unavailable: "
                f"{self.dp_etp_unsupported_reason}"
            )

    def _init_dp_etp_dispatcher(
        self,
        global_capacity: Optional[int],
        required_staging_bytes: Optional[int],
    ) -> None:
        if not is_hygon():
            self.dp_etp_unsupported_reason = "accelerator is not Hygon"
            return

        unsupported_reason = None
        if self.tp_size != 1:
            unsupported_reason = f"tp_size must be 1, got {self.tp_size}"
        elif self.dp_size != 8:
            unsupported_reason = f"dp_size must be 8, got {self.dp_size}"
        elif self.etp_size != 8:
            unsupported_reason = f"etp_size must be 8, got {self.etp_size}"
        elif self.dp_group.rank_list != self.etp_group.rank_list:
            unsupported_reason = "DP and ETP group rank lists differ"
        elif self.dp_group.rank_in_group != self.etp_group.rank_in_group:
            unsupported_reason = "DP and ETP group rank positions differ"
        elif global_capacity is None or int(global_capacity) <= 0:
            unsupported_reason = (
                "BF16, MTP=1, a 16-byte-aligned packed row and a positive "
                "global token capacity are required"
            )

        if unsupported_reason is not None:
            self.dp_etp_unsupported_reason = unsupported_reason
            return

        assert global_capacity is not None
        global_capacity_int = int(global_capacity)
        manager = self.etp_group.get_custom_ar_manager
        if (
            manager is None
            or manager.disabled
            or not getattr(manager, "supports_varlen_collectives", False)
        ):
            self.dp_etp_unsupported_reason = (
                "Hygon custom manager is unavailable, lacks full HSW/P2P, or "
                "does not expose varlen AG/RS"
            )
            return
        if (
            required_staging_bytes is not None
            and int(required_staging_bytes) > manager.max_size
        ):
            self.dp_etp_unsupported_reason = (
                "global token capacity requires "
                f"{required_staging_bytes} staging bytes, but the custom "
                f"manager has {manager.max_size}"
            )
            return

        self.dp_etp_dispatcher = MoEDPETPVarlenTokenDispatcher(
            self.n_experts,
            global_capacity_int,
            tp_group=self.tp_group,
            dp_group=self.dp_group,
            etp_group=self.etp_group,
            ep_group=self.ep_group,
        )

    @override
    def prepare(
        self,
        task_type: TaskType,
        num_tokens: int,
    ) -> None:
        MoEImplBase.prepare(self, task_type, num_tokens)
        if task_type == TaskType.Prefill:
            raise NotImplementedError(
                "DP+ETP prefill is not implemented for the Hygon "
                "variable-length custom AG/RS path. Use CP+ETP prefill "
                "or disable this DP+ETP decode-only layout for prefill."
            )
        assert self.dp_etp_dispatcher is not None
        self.dp_etp_dispatcher.prepare(num_tokens, enabled=task_type == TaskType.Decode)

    @override
    def need_token_dispatch(self) -> bool:
        return self._get_active_dp_etp_dispatcher() is not None

    def _get_active_dp_etp_dispatcher(self):
        if (
            self.dp_etp_dispatcher is not None
            and self.dp_etp_dispatcher.enabled_for_step
        ):
            return self.dp_etp_dispatcher
        return None

    @override
    def enter_moe(
        self,
        x: BatchedRoutedActivation,
        topk_weights: torch.Tensor,
        *,
        may_fuse_quant: Optional[str] = None,
        may_fuse_quant_act_kwargs: dict = {},
        may_fuse_quant_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32,
        layer_id: Optional[int] = None,
    ) -> tuple[BatchedRoutedActivation, Optional[torch.Tensor]]:
        dispatcher = self._get_active_dp_etp_dispatcher()
        if dispatcher is not None:
            return dispatcher.enter_moe(
                x,
                topk_weights,
                may_fuse_quant=may_fuse_quant,
                may_fuse_quant_act_kwargs=may_fuse_quant_act_kwargs,
                may_fuse_quant_scale_format=may_fuse_quant_scale_format,
                layer_id=layer_id,
            )
        return x, topk_weights

    @override
    def enter_moe_dispatch_streaming(
        self,
        x: BatchedRoutedActivation,
        topk_weights: torch.Tensor,
        *,
        may_fuse_quant: Optional[str] = None,
        may_fuse_quant_act_kwargs: dict = {},
        may_fuse_quant_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32,
        layer_id: Optional[int] = None,
    ) -> tuple[
        BatchedRoutedActivation, Optional[torch.Tensor], Optional[torch.cuda.Stream]
    ]:
        dispatcher = self._get_active_dp_etp_dispatcher()
        if dispatcher is not None:
            return dispatcher.enter_moe_dispatch_streaming(
                x,
                topk_weights,
                may_fuse_quant=may_fuse_quant,
                may_fuse_quant_act_kwargs=may_fuse_quant_act_kwargs,
                may_fuse_quant_scale_format=may_fuse_quant_scale_format,
                layer_id=layer_id,
            )
        return x, topk_weights, None

    @override
    def exit_moe_prefer_before_local_sum(self) -> bool:
        return False

    @override
    def exit_moe_after_local_sum(
        self, local_sum_result: torch.Tensor, *, maybe_inplace: bool = True
    ) -> torch.Tensor:
        dispatcher = self._get_active_dp_etp_dispatcher()
        if dispatcher is not None:
            return dispatcher.exit_moe_after_local_sum(
                local_sum_result, maybe_inplace=maybe_inplace
            )
        if self.etp_size > 1:
            local_sum_result = eval_lazy(local_sum_result)
            local_sum_result = self.etp_group.all_reduce(
                local_sum_result, maybe_inplace=maybe_inplace
            )
        return local_sum_result

    @override
    def exit_moe_reduce_rank_lists(self) -> Optional[Sequence[Sequence[int]]]:
        return self.etp_group.rank_lists

    @property
    def requires_empty_token_collective(self) -> bool:
        return True
