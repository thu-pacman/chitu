# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional
import functools
from typing_extensions import override
from logging import getLogger

import torch

from chitu.checkpoint_prefix import CheckpointPrefix
from chitu.quantization.base import (
    QuantizedLinearBase,
    QuantizedMoeExpertsUnmerged,
    QuantizedMoeExpertsMerged,
    QuantizedAbsorbGemmBase,
)
from chitu.quantization.registry import QuantizationRegistry
from chitu.ops.quant import (
    linear,
    blockfp8_gemm,
    weight_only_blockfp8_gemm,
    blockfp8_weight_dequant,
    blockfp8_act_quant,
    blockfp8_einsum_shc_hdc_shd,
    weight_only_blockfp8_gemm_marlin,
)
from chitu.ops.utils import make_op_dispatcher
from chitu.ops.quant.blockfp8.matmul import blockfp8_gemm_wants_packed_ue8m0_scale
from chitu.device_type import get_device_name, is_muxi, is_nvidia
from chitu.utils import fp8_hw_instructions_allowed
from chitu.blockfp8_shape import (
    DEFAULT_ROUND_SCALE_TO_POW2,
    DEFAULT_SCALE_BLOCK_SHAPE,
    blockfp8_scale_dtype,
    blockfp8_scale_shape,
)

from chitu.cuda_graph import is_warming_up_or_cuda_graph_capture
from chitu.native_layout import (
    NativeLayoutMixin,
    MarlinNativeLayoutWeight,
    MarlinNativeLayoutScale,
    DeepGemmScale,
)
from chitu.moe.batched_expert_result import BatchedExpertResult
from chitu.moe.batched_routed_activation import (
    BatchedRoutedActivation,
    IndexedBatchedRoutedActivation,
    IndexedBatchedRoutedActivationWithScale,
    IndexedBatchedRoutedActivationWithPaddedPerExpertCnt,
    IndexedBatchedRoutedActivationWithScaleAndPaddedPerExpertCnt,
    PerExpertDenseBatchedRoutedActivationMinimal,
)

from chitu.optdep import chitu_backend, triton, deep_gemm

has_marlin = bool(chitu_backend) and hasattr(chitu_backend, "gptq_marlin_gemm")

if triton:
    from chitu.moe.experts import fused_experts_fp8
if deep_gemm:
    from chitu.moe.experts import deepgemm_masked_fused_expert
    from chitu.moe.experts import deepgemm_contiguous_fused_expert

logger = getLogger(__name__)


def _blockfp8_weight_storage_dtype() -> torch.dtype:
    """The FP8 payload storage the platform can hold.

    Platforms declared by `infer.raise_lower_bit_float_to` to lack FP8 support
    cannot hold float8 tensors, so they store the raw payload bytes as uint8.
    The kernels decode either storage, so it is a compatibility concern, not a
    dispatch input.
    """
    if not fp8_hw_instructions_allowed():
        return torch.uint8
    return torch.float8_e4m3fn


def _blockfp8_linear_activation_round_scale_to_pow2(
    *,
    round_scale_to_pow2: bool,
    weight_scale: torch.Tensor,
    scale_block_shape: list = DEFAULT_SCALE_BLOCK_SHAPE,
) -> bool:
    if weight_scale.dtype == torch.uint8:
        # MXFP8 checkpoint weight scales are E8M0, but runtime activation scales
        # can stay FP32. This keeps W8A8 tensor-core GEMM while reducing
        # quantization error for sensitive projection layers.
        return False
    return round_scale_to_pow2


def linear_blockfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    x_scale: Optional[torch.Tensor] = None,
    round_scale_to_pow2: bool,
    scale_block_shape: list = DEFAULT_SCALE_BLOCK_SHAPE,
) -> torch.Tensor:
    """
    Linear with blockfp8-quantized weights and activations (FP8 compute).

    Args:
        x (torch.Tensor): The input tensor, maybe in fp16, bf16 or fp8. If in fp8,
            `x_scale` should also be set.
        weight (torch.Tensor): The weight tensor, in fp8.
        bias (Optional[torch.Tensor]): The bias tensor to be added. Default is None.
        x_scale: The scale of the input tensor, if the input tensor is quantized.
        round_scale_to_pow2: Round scale to powers of 2. But it does not necessarily
            mean the scale must be stored as a 8-bit integer. Implementations are
            free to pick a storage data type for it.

    Returns:
        torch.Tensor: The result of the linear transformation.
    """

    assert weight.element_size() == 1

    x_shape = x.shape
    if x.dtype in {torch.float16, torch.bfloat16}:
        x = x.view(-1, x_shape[-1])
        act_round_scale_to_pow2 = _blockfp8_linear_activation_round_scale_to_pow2(
            round_scale_to_pow2=round_scale_to_pow2,
            weight_scale=weight_scale,
            scale_block_shape=scale_block_shape,
        )
        # On SM100 the GEMM below goes to DeepGEMM, which wants the scales in
        # its packed UE8M0 layout. Emitting them from the quant kernel avoids
        # DeepGEMM's `transpose_and_pack_fp32_into_ue8m0` kernel per GEMM.
        packed_ue8m0 = act_round_scale_to_pow2 and (
            blockfp8_gemm_wants_packed_ue8m0_scale(
                round_scale_to_pow2=round_scale_to_pow2,
                scale_block_shape=scale_block_shape,
            )
        )
        x, x_scale = blockfp8_act_quant(
            x,
            scale_block_shape=scale_block_shape,
            round_scale_to_pow2=act_round_scale_to_pow2,
            packed_ue8m0=packed_ue8m0,
        )
    elif x.dtype == torch.float8_e4m3fn:
        assert x_scale is not None
        x = x.view(-1, x_shape[-1])
        if x_scale.dtype == torch.int32:
            # Already in DeepGEMM's packed UE8M0 sfa layout (Step 2c: the
            # producing RMSNorm emitted it). It is MN-major and TMA padded,
            # so it is deliberately not contiguous and must not be reshaped;
            # it is already 2D `[rows, ceil(sf_k / 4)]`.
            assert x_scale.dim() == 2 and x_scale.shape[0] == x.shape[0], (
                f"packed UE8M0 activation scale shape {tuple(x_scale.shape)} does "
                f"not match activation rows {x.shape[0]}"
            )
        else:
            x_scale = x_scale.view(-1, x_scale.shape[-1])
    else:
        raise ValueError(f"Unsupported input type: {x.dtype}")
    assert weight_scale is not None
    y = blockfp8_gemm(
        x,
        x_scale,
        weight,
        weight_scale,
        round_scale_to_pow2=round_scale_to_pow2,
        scale_block_shape=scale_block_shape,
    )
    if bias is not None:
        y = (y + bias).to(y.dtype)
    return y.view(x_shape[:-1] + y.shape[-1:])


def weight_only_linear_blockfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    scale_block_shape: list = DEFAULT_SCALE_BLOCK_SHAPE,
) -> torch.Tensor:
    """
    Linear with blockfp8-quantized weights and unquantized (weight-only) 16-bit
    activations.

    The FP8 payloads are decoded in software instead of running FP8 compute; the
    weight storage is the raw uint8 payload bytes on platforms without FP8 support
    (see `infer.raise_lower_bit_float_to`).
    """

    assert weight.element_size() == 1

    if x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError(f"Unsupported input type: {x.dtype}")
    try:
        y = weight_only_blockfp8_gemm(
            x,
            weight,
            weight_scale,
            scale_block_shape=scale_block_shape,
        )
        if bias is not None:
            y += bias
        return y
    except NotImplementedError:
        logger.warning(
            f"Weight-only FP8 fused gemm not implemented for {get_device_name()}, falling back to dequant conversion"
        )
        # The uint8-storage dequant is guaranteed here: the weight-only path is
        # only used when `raise_lower_bit_float_to` declares the platform cannot
        # run FP8 compute, so `impl="auto"` resolves to a uint8-storage
        # implementation.
        weight_dequanted = blockfp8_weight_dequant(
            weight,
            weight_scale,
            scale_block_shape=scale_block_shape,
        )
        return linear(x, weight_dequanted, bias)


@QuantizationRegistry.register_linear(
    "blockfp8", "blockfp8", when=lambda _: fp8_hw_instructions_allowed()
)
class Blockfp8Linear(QuantizedLinearBase):
    """
    blockfp8 quantized linear layer: blockfp8 weights, blockfp8-quantized activations.
    """

    # FP8 payload storage of the `weight` parameter, following what the platform
    # can hold (see `_blockfp8_weight_storage_dtype`).
    @property
    def weight_storage_dtype(self) -> torch.dtype:
        # See `_blockfp8_weight_storage_dtype`.
        return _blockfp8_weight_storage_dtype()

    def __init__(
        self,
        ############################################
        # Common parameters for all quantizations
        in_features: int,
        out_features: int,
        has_bias: bool = False,
        *,
        ############################################
        # Parameters specific to this quantization
        bias_dtype=None,
        round_scale_to_pow2: bool = DEFAULT_ROUND_SCALE_TO_POW2,
        scale_block_shape: list = DEFAULT_SCALE_BLOCK_SHAPE,
    ):
        """
        Linear layer with blockfp8 quantization

        Additional args of this inheritance:
            bias_dtype: Data type for bias. Only applied when `has_bias` is True.
            scale_block_shape: Scale block shape ``[out_blk, in_blk]``. Defaults to
                ``[128, 128]``.
            round_scale_to_pow2: Round scale to powers of 2. But it does not necessarily
                mean the scale must be stored as a 8-bit integer. Implementations are
                free to pick a storage data type for it.
        """

        super().__init__(in_features, out_features, has_bias)

        dtype = self.weight_storage_dtype
        assert dtype.itemsize == 1

        self.round_scale_to_pow2 = round_scale_to_pow2
        self.scale_block_shape = scale_block_shape

        self.register_parameter(
            "weight",
            torch.nn.Parameter(
                torch.empty((out_features, in_features), dtype=dtype),
                requires_grad=False,
            ),
        )

        scale_rows, scale_cols = blockfp8_scale_shape(
            out_features,
            in_features,
            scale_block_shape=scale_block_shape,
        )
        self.register_parameter(
            "scale",
            torch.nn.Parameter(
                torch.empty(
                    scale_rows,
                    scale_cols,
                    dtype=blockfp8_scale_dtype(round_scale_to_pow2, scale_block_shape),
                ),
                requires_grad=False,
            ),
        )

        if has_bias:
            self.register_parameter(
                "bias",
                torch.nn.Parameter(
                    torch.empty(out_features, dtype=bias_dtype), requires_grad=False
                ),
            )
        else:
            self.register_parameter("bias", None)

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        return linear_blockfp8(
            x,
            self.weight,
            self.scale,
            self.bias,
            round_scale_to_pow2=self.round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
        )


# The no-activation-quantization selection of the blockfp8 chain: bf16 activations
# computed against software-decoded FP8 weights. The chain walk prefers the
# FP8-compute selections whenever their kernels are available, so this class
# serves the requests that fall through to the no-activation-quantization
# selection - including rules that explicitly request it on FP8-capable
# platforms.
@QuantizationRegistry.register_linear("blockfp8", None, when=lambda _: True)
class Blockfp8LinearWeightOnly(Blockfp8Linear):
    """
    blockfp8 quantized linear layer with unquantized (weight-only) 16-bit
    activations.
    """

    @torch.no_grad()
    def forward(self, x) -> torch.Tensor:
        return weight_only_linear_blockfp8(
            x,
            self.weight,
            self.scale,
            self.bias,
            scale_block_shape=self.scale_block_shape,
        )


@QuantizationRegistry.register_linear(
    "blockfp8",
    None,
    priority=1,
    when=lambda quant_kwargs: (
        has_marlin
        and blockfp8_scale_dtype(
            quant_kwargs.get("round_scale_to_pow2", False),
            quant_kwargs.get("scale_block_shape", DEFAULT_SCALE_BLOCK_SHAPE),
        )
        != torch.uint8
    ),
)
class Blockfp8LinearMarlinLayout(NativeLayoutMixin, Blockfp8LinearWeightOnly):
    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(self.weight, MarlinNativeLayoutWeight)
        self.apply_native_layout(self.scale, MarlinNativeLayoutScale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return weight_only_blockfp8_gemm_marlin(
            x,
            self.get_native_layout_weight(),
            self.get_native_layout_scale(),
        )


@QuantizationRegistry.register_linear(
    "blockfp8",
    "blockfp8",
    when=lambda quant_kwargs: fp8_hw_instructions_allowed()
    and quant_kwargs.get("scale_block_shape", DEFAULT_SCALE_BLOCK_SHAPE)
    == DEFAULT_SCALE_BLOCK_SHAPE
    and bool(deep_gemm)
    and torch.get_default_dtype() == torch.bfloat16
    and (
        torch.cuda.get_device_capability()[0] == 9
        or (
            torch.cuda.get_device_capability()[0] == 10
            and quant_kwargs.get("round_scale_to_pow2", False)
        )
    ),
    priority=1,
)
class Blockfp8LinearDeepGemm(NativeLayoutMixin, Blockfp8Linear):
    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.scale,
            DeepGemmScale,
            mn=self.out_features,
            k=self.in_features,
            disable_ue8m0_cast=not self.round_scale_to_pow2,
        )

    @override
    def forward(self, x) -> torch.Tensor:
        return linear_blockfp8(
            x,
            self.weight,
            self.get_native_layout_scale(),
            self.bias,
            round_scale_to_pow2=self.round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
            # TODO: Call deep_gemm implementation only. No dispatching
        )


def _finalize_fused_experts_sum_output(
    output, hidden_states, topk_weights: Optional[torch.Tensor], inplace: bool
):
    if hasattr(output, "weighted_sum"):
        if (
            inplace
            and isinstance(hidden_states, IndexedBatchedRoutedActivation)
            and hidden_states.activation.dtype == torch.get_default_dtype()
        ):
            out = hidden_states.activation
        else:
            out = None
        return output.weighted_sum(topk_weights, out=out)
    return output


@make_op_dispatcher
def fused_experts_no_sum_blockfp8_indexed(
    hidden_states,
    w1,
    w2,
    *,
    impl: str = "auto",
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    weight_only: bool = False,
    round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    global_num_experts: int = -1,
    experts_start_idx: int = 0,
): ...


fused_experts_no_sum_blockfp8_indexed.register_candidate("triton")
if triton:
    fused_experts_no_sum_blockfp8_indexed.register("triton")(fused_experts_fp8)


fused_experts_no_sum_blockfp8_indexed.register_candidate("deepgemm")
if deep_gemm:
    fused_experts_no_sum_blockfp8_indexed.register("deepgemm")(
        deepgemm_contiguous_fused_expert
    )


@make_op_dispatcher
def fused_experts_sum_blockfp8_indexed(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    impl: str = "auto",
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    weight_only: bool = False,
    round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    global_num_experts: int = -1,
    experts_start_idx: int = 0,
): ...


def _blockfp8_moe_requires_triton(
    *,
    weight_only: bool = False,
    block_shape: Optional[list] = None,
) -> bool:
    # Weight-only FP8
    if weight_only:
        return True
    if not fp8_hw_instructions_allowed():
        return True
    if block_shape is not None:
        block_n, block_k = int(block_shape[0]), int(block_shape[1])
        if block_n != block_k or block_n != 128:
            return True
    return False


@fused_experts_sum_blockfp8_indexed.register_auto
@fused_experts_no_sum_blockfp8_indexed.register_auto
def _auto_fused_experts_sum_blockfp8_indexed(
    *,
    weight_only: bool = False,
    block_shape: Optional[list] = None,
) -> str:
    if _blockfp8_moe_requires_triton(weight_only=weight_only, block_shape=block_shape):
        if triton:
            return "triton"
        raise NotImplementedError(
            "No triton implementation for weight-only / MXFP8 blockfp8 MoE"
        )

    if not is_warming_up_or_cuda_graph_capture():
        # Prefill (no CUDA graph warmup/capture phase) prefers deepgemm contiguous
        if deep_gemm:
            return "deepgemm"
        elif triton:
            return "triton"
    else:
        # Decode (CUDA graph warmup/capture phase) prefers triton
        if triton:
            return "triton"
        elif deep_gemm:
            return "deepgemm"

    raise NotImplementedError("No available implementation for indexed blockfp8 MoE")


@fused_experts_sum_blockfp8_indexed.register("triton", available=bool(triton))
@fused_experts_sum_blockfp8_indexed.register("deepgemm", available=bool(deep_gemm))
def _fused_experts_sum_blockfp8_indexed_any(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    activation: str = "silu",
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    weight_only: bool = False,
    round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    global_num_experts: int = -1,
    experts_start_idx: int = 0,
    impl: str,
):
    output = fused_experts_no_sum_blockfp8_indexed(
        hidden_states,
        w1,
        w2,
        impl=impl,
        activation=activation,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=block_shape,
        weight_only=weight_only,
        round_scale_to_pow2=round_scale_to_pow2,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        global_num_experts=global_num_experts,
        experts_start_idx=experts_start_idx,
    )
    return _finalize_fused_experts_sum_output(
        output, hidden_states, topk_weights=topk_weights, inplace=inplace
    )


@make_op_dispatcher
def fused_experts_no_sum_blockfp8_per_expert_dense(
    hidden_states,
    w1,
    w2,
    *,
    impl: str = "auto",
    activation: Optional[str] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
): ...


@fused_experts_no_sum_blockfp8_per_expert_dense.register_auto
def _auto_fused_experts_no_sum_blockfp8_per_expert_dense(
    *,
    block_shape: Optional[list] = None,
):
    if _blockfp8_moe_requires_triton(block_shape=block_shape):
        raise NotImplementedError(
            "No triton implementation for per-expert-dense blockfp8 MoE"
        )
    if deep_gemm:
        return "deepgemm"
    raise NotImplementedError


fused_experts_no_sum_blockfp8_per_expert_dense.register_candidate("deepgemm")
if deep_gemm:
    fused_experts_no_sum_blockfp8_per_expert_dense.register("deepgemm")(
        deepgemm_masked_fused_expert
    )


@make_op_dispatcher
def fused_experts_sum_blockfp8_per_expert_dense(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    impl: str = "auto",
    activation: Optional[str] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
): ...


@fused_experts_sum_blockfp8_per_expert_dense.register_auto
def _auto_fused_experts_sum_blockfp8_per_expert_dense(
    *,
    block_shape: Optional[list] = None,
):
    return _auto_fused_experts_no_sum_blockfp8_per_expert_dense(block_shape=block_shape)


@fused_experts_sum_blockfp8_per_expert_dense.register(
    "deepgemm", available=bool(deep_gemm)
)
def _fused_experts_sum_blockfp8_per_expert_dense_deepgemm(
    hidden_states,
    w1,
    w2,
    topk_weights: Optional[torch.Tensor],
    *,
    inplace: bool = False,
    activation: Optional[str] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    round_scale_to_pow2: bool = False,
    swiglu_limit: Optional[float] = None,
    experts_start_idx: int = 0,
    impl: str,
):
    output = fused_experts_no_sum_blockfp8_per_expert_dense(
        hidden_states,
        w1,
        w2,
        impl=impl,
        activation=activation,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=block_shape,
        round_scale_to_pow2=round_scale_to_pow2,
        swiglu_limit=swiglu_limit,
        experts_start_idx=experts_start_idx,
    )
    return _finalize_fused_experts_sum_output(
        output, hidden_states, topk_weights=topk_weights, inplace=inplace
    )


@QuantizationRegistry.register_moe_experts(
    "blockfp8",
    "blockfp8",
    merge_gate_up=False,
    when=lambda _: fp8_hw_instructions_allowed(),
)
class Blockfp8MoeExpertsUnmerged(QuantizedMoeExpertsUnmerged):
    """
    blockfp8 quantized MoeExperts with unmerged gate and up projection:
    blockfp8 weights, blockfp8-quantized activations.
    """

    # See `Blockfp8Linear.weight_storage_dtype`.
    @property
    def weight_storage_dtype(self) -> torch.dtype:
        # See `_blockfp8_weight_storage_dtype`.
        return _blockfp8_weight_storage_dtype()

    def __init__(
        self,
        ############################################
        # Common parameters for all quantizations
        dim: int,
        moe_inter_dim: int,
        global_n_experts: int,
        experts_start_idx: int,
        experts_end_idx: int,
        n_activated_experts: int,
        checkpoint_prefix: str | CheckpointPrefix,
        ############################################
        # Parameters specific to this quantization
        round_scale_to_pow2: bool = DEFAULT_ROUND_SCALE_TO_POW2,
        scale_block_shape: list = DEFAULT_SCALE_BLOCK_SHAPE,
    ):
        super().__init__(
            dim,
            moe_inter_dim,
            global_n_experts,
            experts_start_idx,
            experts_end_idx,
            n_activated_experts,
            checkpoint_prefix,
        )

        self.round_scale_to_pow2 = round_scale_to_pow2
        self.scale_block_shape = scale_block_shape
        scale_dtype = blockfp8_scale_dtype(round_scale_to_pow2, scale_block_shape)
        gate_scale_rows, gate_scale_cols = blockfp8_scale_shape(
            moe_inter_dim,
            dim,
            scale_block_shape=scale_block_shape,
        )
        down_scale_rows, down_scale_cols = blockfp8_scale_shape(
            dim,
            moe_inter_dim,
            scale_block_shape=scale_block_shape,
        )

        # Some platforms do not support float8, but we can run them with `infer.raise_lower_bit_float_to=bfloat16`.
        # However, we need to treat float8 items as uint8 first, to avoid the missing ops on these platforms.
        dtype = self.weight_storage_dtype
        assert dtype.itemsize == 1

        self.gate_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, moe_inter_dim, self.dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.up_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, moe_inter_dim, self.dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.gate_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                gate_scale_rows,
                gate_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        self.up_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                gate_scale_rows,
                gate_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, self.dim, moe_inter_dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                down_scale_rows,
                down_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )

    def _ith_expert_linear(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        x: torch.Tensor,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One expert's projection (gate / up / down) with this class's act scheme."""
        return linear_blockfp8(
            x,
            weight,
            scale,
            None,
            x_scale=x_scale,
            round_scale_to_pow2=self.round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
        )

    @override
    def forward_ith_expert_gate(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._ith_expert_linear(
            self.gate_proj_weight[i], self.gate_proj_scale[i], x, x_scale
        )

    @override
    def forward_ith_expert_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._ith_expert_linear(
            self.up_proj_weight[i], self.up_proj_scale[i], x, x_scale
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return self._ith_expert_linear(
            self.down_proj_weight[i], self.down_proj_scale[i], x
        )


# The no-activation-quantization selection of the blockfp8 chain: bf16 activations
# computed against software-decoded FP8 weights. The chain walk prefers the
# FP8-compute selections whenever their kernels are available, so this class
# serves the requests that fall through to the no-activation-quantization
# selection - including rules that explicitly request it on FP8-capable
# platforms.
@QuantizationRegistry.register_moe_experts(
    "blockfp8", None, merge_gate_up=False, when=lambda _: True
)
class Blockfp8MoeExpertsUnmergedWeightOnly(Blockfp8MoeExpertsUnmerged):
    """
    blockfp8 quantized MoeExperts with unmerged gate and up projection, with bf16
    activations (weight-only).
    """

    def _ith_expert_linear(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        x: torch.Tensor,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_scale is not None:
            raise ValueError("Weight-only FP8 does not support pre-quantized input")
        return weight_only_linear_blockfp8(
            x,
            weight,
            scale,
            None,
            scale_block_shape=self.scale_block_shape,
        )


@QuantizationRegistry.register_moe_experts(
    "blockfp8",
    "blockfp8",
    merge_gate_up=True,
    when=lambda _: fp8_hw_instructions_allowed(),
)
class Blockfp8MoeExpertsMerged(NativeLayoutMixin, QuantizedMoeExpertsMerged):
    """
    blockfp8 quantized MoeExperts with merged gate and up projection:
    blockfp8 weights, blockfp8-quantized activations.
    """

    # See `Blockfp8Linear.weight_storage_dtype`.
    @property
    def weight_storage_dtype(self) -> torch.dtype:
        # See `_blockfp8_weight_storage_dtype`.
        return _blockfp8_weight_storage_dtype()

    def __init__(
        self,
        ############################################
        # Common parameters for all quantizations
        dim: int,
        moe_inter_dim: int,
        global_n_experts: int,
        experts_start_idx: int,
        experts_end_idx: int,
        n_activated_experts: int,
        checkpoint_prefix: str | CheckpointPrefix,
        ############################################
        # Parameters specific to this quantization
        round_scale_to_pow2: bool = DEFAULT_ROUND_SCALE_TO_POW2,
        scale_block_shape: list = DEFAULT_SCALE_BLOCK_SHAPE,
    ):
        super().__init__(
            dim,
            moe_inter_dim,
            global_n_experts,
            experts_start_idx,
            experts_end_idx,
            n_activated_experts,
            checkpoint_prefix,
        )

        self.round_scale_to_pow2 = round_scale_to_pow2
        self.scale_block_shape = scale_block_shape
        scale_dtype = blockfp8_scale_dtype(round_scale_to_pow2, scale_block_shape)
        gate_up_scale_rows, gate_up_scale_cols = blockfp8_scale_shape(
            moe_inter_dim * 2,
            dim,
            scale_block_shape=scale_block_shape,
        )
        down_scale_rows, down_scale_cols = blockfp8_scale_shape(
            dim,
            moe_inter_dim,
            scale_block_shape=scale_block_shape,
        )

        # Some platforms do not support float8, but we can run them with `infer.raise_lower_bit_float_to=bfloat16`.
        # However, we need to treat float8 items as uint8 first, to avoid the missing ops on these platforms.
        dtype = self.weight_storage_dtype
        assert dtype.itemsize == 1

        self.gate_up_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, moe_inter_dim * 2, self.dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.gate_up_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                gate_up_scale_rows,
                gate_up_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_weight = torch.nn.Parameter(
            torch.empty(
                (self.group_size, self.dim, moe_inter_dim),
                dtype=dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_scale = torch.nn.Parameter(
            torch.empty(
                self.group_size,
                down_scale_rows,
                down_scale_cols,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )

    def init_native_layout(self):
        super().init_native_layout()
        if (
            self.gate_up_proj_weight.dtype == torch.float8_e4m3fn
            and blockfp8_gemm_wants_packed_ue8m0_scale(
                round_scale_to_pow2=self.round_scale_to_pow2,
                scale_block_shape=self.scale_block_shape,
            )
        ):
            # Store the layout consumed by both DeepGEMM and Triton as the
            # parameter itself, so expert migration updates captured GEMMs too.
            for scale, weight in (
                (self.gate_up_proj_scale, self.gate_up_proj_weight),
                (self.down_proj_scale, self.down_proj_weight),
            ):
                self.apply_native_layout(
                    scale,
                    DeepGemmScale,
                    mn=weight.shape[1],
                    k=weight.shape[2],
                    num_groups=self.group_size,
                    disable_ue8m0_cast=False,
                )

    def _blockfp8_moe_activation_kwargs(self) -> dict:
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

    @override
    @functools.singledispatchmethod
    def forward_no_sum(
        self, routed_x: BatchedRoutedActivation, impl: str = "auto"
    ) -> BatchedExpertResult:
        return super().forward_no_sum(routed_x, impl=impl)

    def _resolve_runtime_weights(self):
        """Weights (and the weight-only flag) the fused-experts ops consume.

        Returns `(gate_up_weight, gate_up_scale, down_weight, down_scale,
        fused_weight_only)`, or None when the fused-experts ops are unavailable and
        the per-expert fallback path must be used instead.
        """
        if triton:
            # FP8 compute: the fused-experts ops consume the FP8 weights directly.
            return (
                self.gate_up_proj_weight,
                self.gate_up_proj_scale,
                self.down_proj_weight,
                self.down_proj_scale,
                False,
            )
        return None

    @forward_no_sum.register
    def _(
        self, routed_x: IndexedBatchedRoutedActivation, impl: str = "auto"
    ) -> BatchedExpertResult:
        resolved = self._resolve_runtime_weights()
        if resolved is None:
            return super().forward_no_sum(routed_x, impl=impl)
        (
            gate_up_proj_weight,
            gate_up_proj_scale,
            down_proj_weight,
            down_proj_scale,
            fused_weight_only,
        ) = resolved
        return fused_experts_no_sum_blockfp8_indexed(
            routed_x,
            w1=gate_up_proj_weight,
            w2=down_proj_weight,
            w1_scale=gate_up_proj_scale,
            w2_scale=down_proj_scale,
            block_shape=self.scale_block_shape,
            round_scale_to_pow2=self.round_scale_to_pow2,
            weight_only=fused_weight_only,
            global_num_experts=self.global_n_experts,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
            **self._blockfp8_moe_activation_kwargs(),
        )

    @forward_no_sum.register
    def _(
        self,
        routed_x: PerExpertDenseBatchedRoutedActivationMinimal,
        impl: str = "auto",
    ) -> BatchedExpertResult:
        resolved = self._resolve_runtime_weights()
        if resolved is None:
            return super().forward_no_sum(routed_x, impl=impl)
        requested_impl = impl
        try:
            impl = fused_experts_no_sum_blockfp8_per_expert_dense.resolve_impl(
                impl=impl
            )
        except NotImplementedError:
            if requested_impl != "auto":
                raise
            return super().forward_no_sum(routed_x, impl=impl)
        (
            gate_up_proj_weight,
            gate_up_proj_scale,
            down_proj_weight,
            down_proj_scale,
            fused_weight_only,
        ) = resolved
        return fused_experts_no_sum_blockfp8_per_expert_dense(
            routed_x,
            w1=gate_up_proj_weight,
            w2=down_proj_weight,
            activation="silu",
            w1_scale=gate_up_proj_scale,
            w2_scale=down_proj_scale,
            block_shape=self.scale_block_shape,
            round_scale_to_pow2=self.round_scale_to_pow2,
            swiglu_limit=self.swiglu_limit,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
        )

    @override
    @functools.singledispatchmethod
    def forward(
        self,
        routed_x: BatchedRoutedActivation,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        return super().forward(routed_x, weights, inplace=inplace, impl=impl)

    @forward.register
    def _(
        self,
        routed_x: IndexedBatchedRoutedActivation,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        resolved = self._resolve_runtime_weights()
        if resolved is None:
            return super().forward(routed_x, weights, inplace=inplace, impl=impl)
        (
            gate_up_proj_weight,
            gate_up_proj_scale,
            down_proj_weight,
            down_proj_scale,
            fused_weight_only,
        ) = resolved
        return fused_experts_sum_blockfp8_indexed(
            routed_x,
            w1=gate_up_proj_weight,
            w2=down_proj_weight,
            topk_weights=weights,
            inplace=inplace,
            w1_scale=gate_up_proj_scale,
            w2_scale=down_proj_scale,
            block_shape=self.scale_block_shape,
            round_scale_to_pow2=self.round_scale_to_pow2,
            weight_only=fused_weight_only,
            global_num_experts=self.global_n_experts,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
            **self._blockfp8_moe_activation_kwargs(),
        )

    @forward.register
    def _(
        self,
        routed_x: PerExpertDenseBatchedRoutedActivationMinimal,
        weights: torch.Tensor,
        inplace: bool = False,
        impl: str = "auto",
    ) -> torch.Tensor:
        resolved = self._resolve_runtime_weights()
        if resolved is None:
            return super().forward(routed_x, weights, inplace=inplace, impl=impl)
        requested_impl = impl
        try:
            impl = fused_experts_sum_blockfp8_per_expert_dense.resolve_impl(impl=impl)
        except NotImplementedError:
            if requested_impl != "auto":
                raise
            return super().forward(routed_x, weights, inplace=inplace, impl=impl)
        (
            gate_up_proj_weight,
            gate_up_proj_scale,
            down_proj_weight,
            down_proj_scale,
            _,
        ) = resolved
        return fused_experts_sum_blockfp8_per_expert_dense(
            routed_x,
            w1=gate_up_proj_weight,
            w2=down_proj_weight,
            topk_weights=weights,
            activation="silu",
            inplace=inplace,
            w1_scale=gate_up_proj_scale,
            w2_scale=down_proj_scale,
            block_shape=self.scale_block_shape,
            round_scale_to_pow2=self.round_scale_to_pow2,
            swiglu_limit=self.swiglu_limit,
            experts_start_idx=self.experts_start_idx,
            impl=impl,
        )

    @override
    def forward_ith_expert_gate_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return linear_blockfp8(
            x,
            self.gate_up_proj_weight[i],
            self.gate_up_proj_scale[i],
            None,
            x_scale=x_scale,
            round_scale_to_pow2=self.round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return linear_blockfp8(
            x,
            self.down_proj_weight[i],
            self.down_proj_scale[i],
            None,
            round_scale_to_pow2=self.round_scale_to_pow2,
            scale_block_shape=self.scale_block_shape,
        )


# The no-activation-quantization selection of the blockfp8 chain: bf16 activations
# computed against software-decoded FP8 weights. The chain walk prefers the
# FP8-compute selections whenever their kernels are available, so this class
# serves the requests that fall through to the no-activation-quantization
# selection - including rules that explicitly request it on FP8-capable
# platforms.
@QuantizationRegistry.register_moe_experts(
    "blockfp8", None, merge_gate_up=True, when=lambda _: True
)
class Blockfp8MoeExpertsMergedWeightOnly(Blockfp8MoeExpertsMerged):
    """
    blockfp8 quantized MoeExperts with merged gate and up projection, with bf16
    activations (weight-only).
    """

    def _resolve_runtime_weights(self):
        if not triton:
            return None
        if is_nvidia() or is_muxi():
            # The fused-experts ops decode the FP8 payload bits
            # in-kernel (weight-only GEMM).
            return (
                self.gate_up_proj_weight,
                self.gate_up_proj_scale,
                self.down_proj_weight,
                self.down_proj_scale,
                True,
            )
        logger.warning(
            f"Weight-only FP8 fused gemm not implemented for {get_device_name()}, falling back to dequant conversion"
        )
        # The dequant implementation follows the auto selection; every
        # implementation decodes either payload storage.
        return (
            blockfp8_weight_dequant(
                self.gate_up_proj_weight,
                self.gate_up_proj_scale,
                scale_block_shape=self.scale_block_shape,
            ),
            None,
            blockfp8_weight_dequant(
                self.down_proj_weight,
                self.down_proj_scale,
                scale_block_shape=self.scale_block_shape,
            ),
            None,
            False,
        )

    @override
    def forward_ith_expert_gate_up(
        self, i: int, x: torch.Tensor, x_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if x_scale is not None:
            raise ValueError("Weight-only FP8 does not support pre-quantized input")
        return weight_only_linear_blockfp8(
            x,
            self.gate_up_proj_weight[i],
            self.gate_up_proj_scale[i],
            None,
            scale_block_shape=self.scale_block_shape,
        )

    @override
    def forward_ith_expert_down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return weight_only_linear_blockfp8(
            x,
            self.down_proj_weight[i],
            self.down_proj_scale[i],
            None,
            scale_block_shape=self.scale_block_shape,
        )


@QuantizationRegistry.register_absorb_gemm(
    "blockfp8", "blockfp8", when=lambda _: fp8_hw_instructions_allowed()
)
class Blockfp8AbsorbGemm(QuantizedAbsorbGemmBase):
    # See `Blockfp8Linear.weight_storage_dtype`.
    @property
    def weight_storage_dtype(self) -> torch.dtype:
        # See `_blockfp8_weight_storage_dtype`.
        return _blockfp8_weight_storage_dtype()

    def __init__(
        self,
        ############################################
        # Common parameters for all quantizations
        n_heads: int,
        in_features_per_head: int,
        out_features_per_head: int,
        *,
        ############################################
        # Parameters specific to this quantization
        scale_block_shape: list = DEFAULT_SCALE_BLOCK_SHAPE,
        round_scale_to_pow2: bool = DEFAULT_ROUND_SCALE_TO_POW2,
    ):
        super().__init__(n_heads, in_features_per_head, out_features_per_head)

        # Some platforms do not support float8, but we can run them with `infer.raise_lower_bit_float_to=bfloat16`.
        # However, we need to treat float8 items as uint8 first, to avoid the missing ops on these platforms.
        dtype = self.weight_storage_dtype

        out_blk, in_blk = scale_block_shape
        self.scale_block_shape = scale_block_shape
        group_n, group_k = scale_block_shape

        self.weight = torch.nn.Parameter(
            torch.empty(
                n_heads, out_features_per_head, in_features_per_head, dtype=dtype
            ),
            requires_grad=False,
        )

        if out_features_per_head % out_blk != 0:
            raise NotImplementedError(
                f"This model does not support infer.mla_absorb=absorb-without-precomp because otherwise "
                f"out_features_per_head({out_features_per_head}) of the absorbing group gemm will not be "
                f"a multiple of scale block out_blk({out_blk}). Please use infer.mla_absorb=none or "
                f"infer.mla_absorb=absorb instead."
            )
        if in_features_per_head % in_blk != 0:
            raise NotImplementedError(
                f"This model does not support infer.mla_absorb=absorb-without-precomp because otherwise "
                f"in_features_per_head({in_features_per_head}) of the absorbing group gemm will not be "
                f"a multiple of scale block in_blk({in_blk}). Please use infer.mla_absorb=none or "
                f"infer.mla_absorb=absorb instead."
            )
        scale_rows, scale_cols = blockfp8_scale_shape(
            out_features_per_head,
            in_features_per_head,
            scale_block_shape=scale_block_shape,
        )
        self.scale = torch.nn.Parameter(
            torch.empty(
                n_heads,
                scale_rows,
                scale_cols,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.group_n = group_n
        self.group_k = group_k

    def forward(self, x: torch.Tensor, contiguous_output: bool = False) -> torch.Tensor:
        if x.dim() == 3:
            seq, n_head, n_hidden = x.shape
            bs = None
        else:
            bs, seq, n_head, n_hidden = x.shape
            x = x.view(bs * seq, n_head, n_hidden)

        y = self._einsum(x, contiguous_output)

        if bs is not None:
            y = y.view(bs, seq, y.shape[-2], y.shape[-1])
        return y

    def _einsum(self, x: torch.Tensor, contiguous_output: bool) -> torch.Tensor:
        return blockfp8_einsum_shc_hdc_shd(
            x,
            self.weight,
            self.scale,
            scale_block_shape=self.scale_block_shape,
            group_n=self.group_n,
            group_k=self.group_k,
            weight_only=False,
            contiguous_output=contiguous_output,
        )


# The no-activation-quantization selection of the blockfp8 chain: bf16 activations
# computed against software-decoded FP8 weights. The chain walk prefers the
# FP8-compute selections whenever their kernels are available, so this class
# serves the requests that fall through to the no-activation-quantization
# selection - including rules that explicitly request it on FP8-capable
# platforms.
@QuantizationRegistry.register_absorb_gemm("blockfp8", None, when=lambda _: True)
class Blockfp8AbsorbGemmWeightOnly(Blockfp8AbsorbGemm):
    """
    blockfp8 quantized AbsorbGemm with unquantized (weight-only) 16-bit
    activations.
    """

    def _einsum(self, x: torch.Tensor, contiguous_output: bool) -> torch.Tensor:
        return blockfp8_einsum_shc_hdc_shd(
            x,
            self.weight,
            self.scale,
            scale_block_shape=self.scale_block_shape,
            group_n=self.group_n,
            group_k=self.group_k,
            weight_only=True,
            contiguous_output=contiguous_output,
        )
