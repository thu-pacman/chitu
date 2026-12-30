# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Any, Mapping, Optional
from typing_extensions import override
import itertools
import plum
import torch

if TYPE_CHECKING:
    from chitu.distributed.comm_group import CommGroup

from chitu.checkpoint_prefix import CheckpointPrefix
from chitu.quant_kwargs import WEIGHT_KWARGS
from chitu.ops import silu_and_mul
from chitu.scale_format import ActScaleFormat
from chitu.moe.batched_expert_result import (
    BatchedExpertResult,
    PerTokenBatchedExpertResult,
    PerExpertDenseBatchedExpertResultMinimal,
)
from chitu.moe.batched_routed_activation import (
    BatchedRoutedActivation,
    IndexedBatchedRoutedActivation,
    PerExpertDenseBatchedRoutedActivationMinimal,
)


class QuantizedModuleBase(torch.nn.Module):
    """Common state of every quantized module.

    `weight_kwargs` and `act_kwargs` are the quantization parameters the module
    computes with: the registry injects the selection's request (the weight side
    from the rule and the model, the act side the fallback chain resolved - a
    relaxation of the rule's request at most), and `resolve_quant_defaults`
    fills the declared defaults under them before the class's `__init__` runs,
    so implementations read the keys they consume directly. The mappings may
    contain keys an implementation ignores (they describe other variants or
    sides).
    """

    def __init__(
        self,
        *,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__()
        self.weight_kwargs: dict[str, Any] = dict(weight_kwargs or {})
        self.act_kwargs: dict[str, Any] = dict(act_kwargs or {})

    def try_convert_checkpoint_weight(
        self,
        state_dict: dict[str, Any],
        name: str,
        model_dtype: torch.dtype,
    ) -> bool:
        """Try to convert a checkpoint weight in place before loading.

        Called when the checkpoint weight dtype differs from the model
        parameter dtype. Return True if the module converted the weight.
        Return False only when this module does not apply to the parameter;
        invalid checkpoint formats must raise instead of returning False.
        """
        return False


class QuantizedLinearBase(QuantizedModuleBase):
    """
    Base class for all quantized linear layers.

    Defines the interface that all quantized linear implementations must follow.
    """

    # Set to True by implementations that provide `forward_parallel`, so the
    # parallel linear mixins route tp_size > 1 through it instead of `forward`.
    supports_forward_parallel: bool = False

    def forward_parallel(
        self,
        x: torch.Tensor,
        group: "CommGroup",
        *,
        row_parallel: bool,
        input_is_parallel: bool = False,
        reduce_output: bool = True,
        has_bias: bool = False,
        dst: int = -1,
    ) -> torch.Tensor:
        """TP-aware forward for `supports_forward_parallel` implementations.

        `row_parallel` is True when K is split (row parallel) and False when N
        is split (column parallel). The remaining arguments follow the
        `RowParallelLinearMixIn.forward` contract: `input_is_parallel` tells
        whether `x` is already split along K, `reduce_output=False` returns the
        rank-local partial output for the caller to reduce, `has_bias` tells
        whether the global layer has a bias, and `dst` selects the reduce root.
        """
        raise NotImplementedError

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        *,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(weight_kwargs=weight_kwargs, act_kwargs=act_kwargs)
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = has_bias

    def __repr__(self):
        inheritance_order = []
        for cls in self.__class__.__mro__:
            if cls is torch.nn.Module:
                break
            inheritance_order.append(cls.__name__)
        inheritance_order_str = " <- ".join(inheritance_order)
        return f"{inheritance_order_str}(in_features={self.in_features}, out_features={self.out_features}, has_bias={self.has_bias})"


class QuantizedMoeExpertsBase(QuantizedModuleBase):
    """
    MoE experts after the gate. This module runs locally on one device.

    Inherit from this class for quantization.
    """

    # The act-quantization contract the token dispatchers may fuse into
    # communication, resolved at construction. `act_type` and
    # `act_quant_kwargs` describe the act quantization's semantics; the
    # registry wrapper records them per instance. `act_scale_format` is the
    # storage format the module's consumers prefer for the act scales, for
    # producers that must commit to a representation before the consumer runs
    # (the dispatch-fused quantization): an implementation detail derived from
    # the semantics plus platform facts, never configured. Act schemes with a
    # packed storage variant (blockfp8 on SM100) override `act_scale_format`
    # in `__init__` once their kwargs are resolved.
    act_type: str | None = None
    act_scale_format: ActScaleFormat = ActScaleFormat.FLOAT32

    @property
    def act_quant_kwargs(self) -> dict[str, Any]:
        """Semantic parameters of this module's act quantization.

        The dispatch fusion quantizes activations with exactly these
        parameters before communicating them. Empty for act schemes without
        dispatch-fusable parameters.
        """
        return {}

    def __init__(
        self,
        dim: int,
        moe_inter_dim: int,
        global_n_experts: int,
        experts_start_idx: int,  # fused shared experts included
        experts_end_idx: int,  # fused shared experts included
        n_activated_experts: int,
        checkpoint_prefix: str | CheckpointPrefix,
        swiglu_limit: Optional[float] = None,
        *,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(weight_kwargs=weight_kwargs, act_kwargs=act_kwargs)

        self.dim = dim
        self.moe_inter_dim = moe_inter_dim
        self.global_n_experts = global_n_experts
        self.experts_start_idx = experts_start_idx
        self.experts_end_idx = experts_end_idx
        self.n_activated_experts = n_activated_experts
        self.checkpoint_prefix = checkpoint_prefix
        self.swiglu_limit = swiglu_limit

        self.group_size = self.experts_end_idx - self.experts_start_idx

    def __repr__(self):
        inheritance_order = []
        for cls in self.__class__.__mro__:
            if cls is torch.nn.Module:
                break
            inheritance_order.append(cls.__name__)
        inheritance_order_str = " <- ".join(inheritance_order)
        return f"{inheritance_order_str}(dim={self.dim}, moe_inter_dim={self.moe_inter_dim}, global_n_experts={self.global_n_experts}, n_activated_experts={self.n_activated_experts})"

    def _moe_activation_kwargs(self) -> dict:
        """The fused-experts ops' activation kwargs for this module.

        SwiGLU-OAI models (e.g. MiniMax-M3) set `swiglu_alpha`/`swiglu_beta` on
        the experts module after construction. The defaults reduce SwiGLU-OAI
        to SiLU, so modules without those attributes compute plain SiLU.
        """
        alpha = getattr(self, "swiglu_alpha", 1.0)
        beta = getattr(self, "swiglu_beta", 0.0)
        if alpha != 1.0 or beta != 0.0:
            return {
                "activation": "swigluoai_uninterleave",
                "swiglu_limit": self.swiglu_limit,
                "swiglu_alpha": alpha,
                "swiglu_beta": beta,
            }
        return {
            "activation": "silu",
            "swiglu_limit": self.swiglu_limit,
        }

    def forward_no_sum(
        self, routed_x: BatchedRoutedActivation, impl="auto"
    ) -> BatchedExpertResult:
        """
        Compute all experts but without summing across multiple experts for each token.
        """

        raise NotImplementedError(
            f"No implementatoin found for {type(self)}.forward_no_sum({type(routed_x)})"
        )

    def forward(
        self,
        routed_x: BatchedRoutedActivation,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        """
        Forward pass for the MoE module.

        Args:
            routed_x (torch.Tensor): Input BatchedRoutedActivation.
            weights (torch.Tensor): Routing weights from the gate.
            inplace (bool): If true, `x` may be modified in-place.

        Returns:
             BatchedExpertResult: Output tensor (without local sum).
        """

        y = self.forward_no_sum(routed_x)
        if (
            inplace
            and isinstance(routed_x, IndexedBatchedRoutedActivation)
            and routed_x.activation.dtype == torch.get_default_dtype()
        ):
            out = routed_x.activation
        else:
            out = None
        return y.weighted_sum(weights, out=out)


class QuantizedMoeExpertsUnmerged(QuantizedMoeExpertsBase):
    """
    MoE experts with unmerged gate and up
    """

    def forward_ith_expert_gate(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute the i-th expert's separated gate_proj layer only.

        Override this method to support `self.forward_no_sum_iterative`. You can safely ignore
        this method if you only do fused forward for all experts altogether.
        """

        raise NotImplementedError()

    def forward_ith_expert_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute the i-th expert's separated up_proj layer only.

        Override this method to support `self.forward_no_sum_iterative`. You can safely ignore
        this method if you only do fused forward for all experts altogether.
        """

        raise NotImplementedError()

    def forward_act_fn_unmerged(
        self, gate_out: torch.Tensor, up_out: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute a single expert's activation function only if there is NO merge_gate_up.

        Override this method to support `self.forward_no_sum_iterative`. You can safely ignore
        this method if you only do fused forward for all experts altogether.
        """

        if self.swiglu_limit is not None:
            gate_out = torch.clamp(gate_out, max=self.swiglu_limit)
            up_out = torch.clamp(up_out, min=-self.swiglu_limit, max=self.swiglu_limit)
        return torch.nn.functional.silu(gate_out) * up_out

    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the i-th expert's down_proj layer only.

        Override this method to support `self.forward_no_sum_iterative`. You can safely ignore
        this method if you only do fused forward for all experts altogether.
        """

        raise NotImplementedError()

    @override
    @plum.dispatch
    def forward_no_sum(
        self, routed_x: IndexedBatchedRoutedActivation, impl="auto"
    ) -> PerTokenBatchedExpertResult:
        """
        Sequantially iterate through each expert and compute the output.

        This is a fallback method for IndexedBatchedRoutedActivation input, in case there is
        no fused forward implementation. This method requires the `forward_ith_expert_*`
        methods to be implemented.
        """
        routed_x = routed_x.as_local_expert_ids(
            self.experts_start_idx, self.experts_end_idx
        )

        x, indices = routed_x.activation, routed_x.token_to_expert_indices
        if hasattr(routed_x, "activation_scale"):
            x_scale = routed_x.activation_scale
        else:
            x_scale = None

        flattened_indices = indices.flatten()
        in_range_indices = flattened_indices[
            (flattened_indices >= 0)
            & (flattened_indices < self.experts_end_idx - self.experts_start_idx)
        ]
        activated_expert_ids = {
            i
            for i, cnt in enumerate(torch.bincount(in_range_indices).tolist())
            if cnt > 0
        }

        xs = []
        x_scales = []
        for i in range(self.experts_end_idx - self.experts_start_idx):
            this_x = None
            this_x_scale = None
            if i in activated_expert_ids:
                idx, top = torch.where(indices == i)
                this_x = x[idx]
                if x_scale is not None:
                    this_x_scale = x_scale[idx]
            xs.append(this_x)
            x_scales.append(this_x_scale)

        assert len(xs) == self.group_size
        assert len(x_scales) == self.group_size
        act = []
        for i, xs_i, x_scales_i in zip(itertools.count(), xs, x_scales):
            out = None
            if xs_i is not None:
                out = self.forward_act_fn_unmerged(
                    self.forward_ith_expert_gate(i, xs_i, x_scales_i),
                    self.forward_ith_expert_up(i, xs_i, x_scales_i),
                )
            act.append(out)

        down_proj_outs = []
        for i, acti in enumerate(act):
            down_proj_out = None
            if acti is not None:
                down_proj_out = self.forward_ith_expert_down(i, acti)
            down_proj_outs.append(down_proj_out)

        y = torch.zeros(
            indices.shape[0],
            indices.shape[1],
            x.shape[-1],
            device=x.device,
            dtype=torch.get_default_dtype(),
        )  # NOTE: Don't use x.dtype beause it may be quantized by subclasses
        for i in range(self.experts_end_idx - self.experts_start_idx):
            if i in activated_expert_ids:
                idx, top = torch.where(indices == i)
                assert y.dtype == down_proj_outs[i].dtype
                y[idx, top] = down_proj_outs[i]
        return PerTokenBatchedExpertResult(y)

    @override
    @plum.dispatch
    def forward_no_sum(
        self, routed_x: PerExpertDenseBatchedRoutedActivationMinimal, impl="auto"
    ) -> PerExpertDenseBatchedExpertResultMinimal:
        """
        Sequantially iterate through each expert and compute the output.

        This is a fallback method for PerExpertDenseBatchedRoutedActivationMinimal input, in case there is
        no fused forward implementation. This method requires the `forward_ith_expert_*`
        methods to be implemented.
        """

        routed_x = routed_x.as_local_expert_ids(
            self.experts_start_idx, self.experts_end_idx
        )

        n_tokens_per_expert_cpu = routed_x.n_tokens_per_expert.cpu()
        xs = []
        x_scales = []
        for i in range(self.group_size):
            this_x = None
            this_x_scale = None
            if n_tokens_per_expert_cpu[i] > 0:
                this_x = routed_x.activation_per_expert[i, : n_tokens_per_expert_cpu[i]]
                if hasattr(routed_x, "activation_scale_per_expert"):
                    this_x_scale = routed_x.activation_scale_per_expert[
                        i, : n_tokens_per_expert_cpu[i]
                    ]
            xs.append(this_x)
            x_scales.append(this_x_scale)

        act = []
        for i, xs_i, x_scales_i in zip(itertools.count(), xs, x_scales):
            out = None
            if xs_i is not None:
                out = self.forward_act_fn_unmerged(
                    self.forward_ith_expert_gate(i, xs_i, x_scales_i),
                    self.forward_ith_expert_up(i, xs_i, x_scales_i),
                )
            act.append(out)

        y = torch.empty_like(
            routed_x.activation_per_expert,
            dtype=torch.get_default_dtype(),
        )  # NOTE: Don't use routed_x.activation_per_expert.dtype beause it may be quantized by subclasses
        for i, acti in enumerate(act):
            if acti is not None:
                yi = self.forward_ith_expert_down(i, acti)
                assert y.dtype == yi.dtype
                y[i, : n_tokens_per_expert_cpu[i]] = yi

        return PerExpertDenseBatchedExpertResultMinimal(y)


class QuantizedMoeExpertsMerged(QuantizedMoeExpertsBase):
    """
    MoE experts with merged gate and up
    """

    def forward_ith_expert_gate_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute the i-th expert's merged gate_up_proj layer only.

        Override this method to support `self.forward_no_sum_iterative`. You can safely ignore
        this method if you only do fused forward for all experts altogether.
        """

        raise NotImplementedError()

    def forward_act_fn_merged(self, gate_up_out: torch.Tensor) -> torch.Tensor:
        """
        Compute a single expert's activation function only if there is merge_gate_up.

        Override this method to support `self.forward_no_sum_iterative`. You can safely ignore
        this method if you only do fused forward for all experts altogether.
        """

        return silu_and_mul(gate_up_out, swiglu_limit=self.swiglu_limit)

    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the i-th expert's down_proj layer only.

        Override this method to support `self.forward_no_sum_iterative`. You can safely ignore
        this method if you only do fused forward for all experts altogether.
        """

        raise NotImplementedError()

    @override
    @plum.dispatch
    def forward_no_sum(
        self, routed_x: IndexedBatchedRoutedActivation, impl="auto"
    ) -> PerTokenBatchedExpertResult:
        """
        Sequantially iterate through each expert and compute the output.

        This is a fallback method for IndexedBatchedRoutedActivation input, in case there is
        no fused forward implementation. This method requires the `forward_ith_expert_*`
        methods to be implemented.
        """

        routed_x = routed_x.as_local_expert_ids(
            self.experts_start_idx, self.experts_end_idx
        )

        x, indices = routed_x.activation, routed_x.token_to_expert_indices
        if hasattr(routed_x, "activation_scale"):
            x_scale = routed_x.activation_scale
        else:
            x_scale = None

        flattened_indices = indices.flatten()
        in_range_indices = flattened_indices[
            (flattened_indices >= 0)
            & (flattened_indices < self.experts_end_idx - self.experts_start_idx)
        ]
        activated_expert_ids = {
            i
            for i, cnt in enumerate(torch.bincount(in_range_indices).tolist())
            if cnt > 0
        }

        xs = []
        x_scales = []
        for i in range(self.experts_end_idx - self.experts_start_idx):
            this_x = None
            this_x_scale = None
            if i in activated_expert_ids:
                idx, top = torch.where(indices == i)
                this_x = x[idx]
                if x_scale is not None:
                    this_x_scale = x_scale[idx]
            xs.append(this_x)
            x_scales.append(this_x_scale)

        assert len(xs) == self.group_size
        assert len(x_scales) == self.group_size
        act = []
        for i, xs_i, x_scales_i in zip(itertools.count(), xs, x_scales):
            out = None
            if xs_i is not None:
                out = self.forward_act_fn_merged(
                    self.forward_ith_expert_gate_up(i, xs_i, x_scales_i)
                )
            act.append(out)

        down_proj_outs = []
        for i, acti in enumerate(act):
            down_proj_out = None
            if acti is not None:
                down_proj_out = self.forward_ith_expert_down(i, acti)
            down_proj_outs.append(down_proj_out)

        y = torch.zeros(
            indices.shape[0],
            indices.shape[1],
            x.shape[-1],
            device=x.device,
            dtype=torch.get_default_dtype(),
        )  # NOTE: Don't use x.dtype beause it may be quantized by subclasses
        for i in range(self.experts_end_idx - self.experts_start_idx):
            if i in activated_expert_ids:
                idx, top = torch.where(indices == i)
                assert y.dtype == down_proj_outs[i].dtype
                y[idx, top] = down_proj_outs[i]
        return PerTokenBatchedExpertResult(y)

    @override
    @plum.dispatch
    def forward_no_sum(
        self, routed_x: PerExpertDenseBatchedRoutedActivationMinimal, impl="auto"
    ) -> PerExpertDenseBatchedExpertResultMinimal:
        """
        Sequantially iterate through each expert and compute the output.

        This is a fallback method for PerExpertDenseBatchedRoutedActivationMinimal input, in case there is
        no fused forward implementation. This method requires the `forward_ith_expert_*`
        methods to be implemented.
        """

        routed_x = routed_x.as_local_expert_ids(
            self.experts_start_idx, self.experts_end_idx
        )

        n_tokens_per_expert_cpu = routed_x.n_tokens_per_expert.cpu()
        xs = []
        x_scales = []
        for i in range(self.group_size):
            this_x = None
            this_x_scale = None
            if n_tokens_per_expert_cpu[i] > 0:
                this_x = routed_x.activation_per_expert[i, : n_tokens_per_expert_cpu[i]]
                if hasattr(routed_x, "activation_scale_per_expert"):
                    this_x_scale = routed_x.activation_scale_per_expert[
                        i, : n_tokens_per_expert_cpu[i]
                    ]
            xs.append(this_x)
            x_scales.append(this_x_scale)

        act = []
        for i, xs_i, x_scales_i in zip(itertools.count(), xs, x_scales):
            out = None
            if xs_i is not None:
                out = self.forward_act_fn_merged(
                    self.forward_ith_expert_gate_up(i, xs_i, x_scales_i)
                )
            act.append(out)

        y = torch.empty_like(
            routed_x.activation_per_expert,
            dtype=torch.get_default_dtype(),
        )  # NOTE: Don't use routed_x.activation_per_expert.dtype beause it may be quantized by subclasses
        for i, acti in enumerate(act):
            if acti is not None:
                yi = self.forward_ith_expert_down(i, acti)
                assert y.dtype == yi.dtype
                y[i, : n_tokens_per_expert_cpu[i]] = yi

        return PerExpertDenseBatchedExpertResultMinimal(y)


class QuantizedAbsorbGemmBase(QuantizedModuleBase):
    """
    The two group GeMMs in "absorb-without-precomp" mode for MLA. This module runs locally on one device.

    Inherit from this class for quantization.
    """

    def __init__(
        self,
        n_heads: int,
        in_features_per_head: int,
        out_features_per_head: int,
        *,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(weight_kwargs=weight_kwargs, act_kwargs=act_kwargs)
        self.n_heads = n_heads
        self.in_features_per_head = in_features_per_head
        self.out_features_per_head = out_features_per_head

    def supports_strided_out(self) -> bool:
        """Whether `forward(x, *, out=...)` writes into `out` without a copy.

        The MLA decode path passes a column slice of a wider, pre-allocated q
        buffer as `out`. Classes whose kernel cannot write into an arbitrary
        strided destination return False; callers then let the class allocate
        its own output.
        """
        return False

    def __repr__(self):
        inheritance_order = []
        for cls in self.__class__.__mro__:
            if cls is torch.nn.Module:
                break
            inheritance_order.append(cls.__name__)
        inheritance_order_str = " <- ".join(inheritance_order)
        return f"{inheritance_order_str}(n_heads={self.n_heads}, in_features_per_head={self.in_features_per_head}, out_features_per_head={self.out_features_per_head})"
