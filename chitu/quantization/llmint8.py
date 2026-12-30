# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Any, Mapping, Optional

import torch
import torch.distributed as dist
from typing_extensions import override

from chitu.optdep import bitsandbytes as bnb
from chitu.quant_kwargs import resolve_quant_defaults, WEIGHT_KWARGS
from chitu.quantization.registry import QuantizationRegistry
from chitu.quantization.base import QuantizedLinearBase

if TYPE_CHECKING:
    from chitu.distributed.comm_group import CommGroup


@QuantizationRegistry.register_linear("llmint8", "llmint8")
@resolve_quant_defaults(WEIGHT_KWARGS["llmint8"])
class LLMInt8Linear(QuantizedLinearBase):
    """
    8-bit linear layer implementation using bitsandbytes.
    """

    supports_forward_parallel = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        *,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
        act_kwargs: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(
            in_features,
            out_features,
            has_bias,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )
        has_fp16_weights = self.weight_kwargs["has_fp16_weights"]
        threshold = self.weight_kwargs["threshold"]

        # Chitu replaces parameters when materializing meta modules. Keep the
        # scales in the state dict so they follow the weight across devices.
        self.state = bnb.MatmulLtState()
        self.state.has_fp16_weights = has_fp16_weights
        self.state.threshold = threshold
        self.state.use_pool = threshold > 0 and not has_fp16_weights
        dtype = torch.float16 if has_fp16_weights else torch.int8
        self.weight = torch.nn.Parameter(
            torch.empty(out_features, in_features, dtype=dtype), requires_grad=False
        )
        self.SCB = (
            None
            if has_fp16_weights
            else torch.nn.Parameter(
                torch.empty(out_features, dtype=torch.float32), requires_grad=False
            )
        )
        self.bias = (
            torch.nn.Parameter(
                torch.empty(out_features, dtype=torch.float16), requires_grad=False
            )
            if has_bias
            else None
        )
        self.state.is_training = False

    def prepare_weight(self, state_dict: dict[str, torch.Tensor], prefix: str) -> None:
        has_fp16_weights = self.state.has_fp16_weights
        weight = state_dict[prefix + "weight"]
        # bitsandbytes serializes the row-major layout as a scalar, not a shard.
        layout = state_dict.pop(prefix + "weight_format", None)
        if layout is not None and layout.item() != 0:
            raise ValueError(f"Expected row-major LLM.int8 weights for {prefix}weight")

        scale_key = prefix + "SCB"
        if weight.dtype == torch.int8:
            if has_fp16_weights:
                raise ValueError(f"Expected floating-point weights for {prefix}weight")
            if (
                scale_key not in state_dict
                or state_dict[scale_key].shape != weight.shape[:1]
            ):
                raise ValueError(f"Expected one {scale_key} scale per output channel")
        elif not weight.is_floating_point() or scale_key in state_dict:
            raise ValueError(f"Invalid LLM.int8 weight or scales for {prefix}weight")
        elif not has_fp16_weights:
            # Match Linear8bitLt.cuda(): CPU and CUDA round some values differently.
            device = weight.device
            if device.type == "cpu" and torch.cuda.is_available():
                device = torch.device("cuda")
            quantized, scales, _ = bnb.functional.int8_vectorwise_quant(
                weight.contiguous().to(device=device, dtype=torch.float16)
            )
            state_dict[prefix + "weight"] = quantized.to(weight.device)
            state_dict[scale_key] = scales.to(weight.device)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "weight"
        if key in state_dict:
            self.prepare_weight(state_dict, prefix)
            state_dict[key] = state_dict[key].contiguous()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.state.has_fp16_weights:
            self.state.reset_grads()
        else:
            self.state.CB, self.state.SCB = self.weight, self.SCB
        bias = self.bias.half() if self.bias is not None else None
        return bnb.matmul(
            x.half().contiguous(), self.weight, bias=bias, state=self.state
        ).to(x.dtype)

    def _int8_weight(self, row_group: Optional["CommGroup"] = None):
        if not self.state.has_fp16_weights:
            return self.weight, self.SCB
        weight = self.weight.half()
        if row_group is not None:
            # BNB derives its scale from each row. Include the global maximum
            # when quantizing a K shard and discard the extra column afterwards.
            maxima = weight.abs().amax(dim=1, keepdim=True)
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=row_group.gpu_group)
            weight = torch.cat((weight, maxima), dim=1)
        quantized, scales, _ = bnb.functional.int8_vectorwise_quant(weight)
        return quantized[:, : self.in_features].contiguous(), scales

    @override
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
        """Match a single BNB projection across TP ranks.

        Row TP splits K, so both scales and the INT32 sum must span all ranks.
        With `reduce_output=False` the caller sums the partial outputs itself:
        each rank dequantizes its own INT32 product with the global scales and
        leaves the cross-rank sum (and bias, which only rank 0 adds) to the
        caller. Column TP preserves K and only changes the outlier shape.
        """
        if not row_parallel and self.state.threshold <= 0:
            return LLMInt8Linear.forward(self, x)
        if not x.numel():
            return x.new_empty(*x.shape[:-1], self.out_features)

        inputs = x.half().reshape(-1, x.shape[-1]).contiguous()
        if input_is_parallel:
            gathered = inputs.new_empty(group.group_size, *inputs.shape)
            group.all_gather_into_tensor(gathered.flatten(0, 1), inputs)
            inputs = gathered.transpose(0, 1).reshape(inputs.size(0), -1)
        activations, scales, outliers = bnb.functional.int8_vectorwise_quant(
            inputs, threshold=self.state.threshold
        )
        weight, weight_scales = self._int8_weight(group if row_parallel else None)
        start = group.rank_in_group * self.in_features
        if row_parallel:
            activations = activations.narrow(1, start, self.in_features).contiguous()
            # Avoid the FP32 fallback for shards that lose cuBLASLt K alignment.
            if self.in_features * group.group_size % 4:
                raise NotImplementedError("LLM.int8 row TP requires K divisible by 4")
            padding = -self.in_features % 4
            if padding:
                activations = torch.nn.functional.pad(activations, (0, padding))
                weight = torch.nn.functional.pad(weight, (0, padding))
        products = bnb.functional.int8_linear_matmul(activations, weight)
        if row_parallel and reduce_output:
            if dst == -1:
                dist.all_reduce(products, group=group.gpu_group)
            else:
                group.reduce(products, dst=dst)

        bias = self.bias.half() if self.bias is not None else None
        if has_bias and reduce_output:
            if bias is None:
                bias = inputs.new_empty(self.out_features)
            group.broadcast(bias, src=group.rank_list[0])
        output = bnb.functional.int8_mm_dequant(
            products, scales, weight_scales, bias=bias
        )
        if outliers is not None and outliers.numel():
            if row_parallel:
                # One owner per column. Restore TP1 order before the FP16 addmm.
                indices = outliers - start
                columns = weight[:, indices.clamp(0, self.in_features - 1)]
                columns.masked_fill_((indices < 0) | (indices >= self.in_features), 0)
                if reduce_output:
                    dist.all_reduce(columns, group=group.gpu_group)
            else:
                columns = weight[:, outliers].contiguous()
            correction = bnb.functional.int8_vectorwise_dequant(
                columns, weight_scales
            ).half()
            if not row_parallel:
                # Changing N can change cuBLAS rounding (64 tokens, 36 outliers,
                # 3072 vs 1536 outputs on H20). Pad only the correction GEMM.
                left = group.rank_in_group * self.out_features
                right = (group.group_size - 1) * self.out_features - left
                output = torch.nn.functional.pad(output, (left, right))
                correction = torch.nn.functional.pad(correction, (0, 0, left, right))
            output.addmm_(inputs[:, outliers].contiguous(), correction.t())
            if not row_parallel:
                output = output[:, left : left + self.out_features].contiguous()
        return output.view(*x.shape[:-1], self.out_features).to(x.dtype)
