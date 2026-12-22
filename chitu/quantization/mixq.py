# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Mapping, Optional

import torch


from chitu.quant_kwargs import resolve_quant_defaults, WEIGHT_KWARGS
from chitu.quantization.registry import QuantizationRegistry
from chitu.quantization.base import QuantizedLinearBase

from chitu.ops.quant import mixq_gemm
from chitu.native_layout import (
    NativeLayoutMixin,
    Packed4BitWeightAlongKContig,
    HygonMixQIntTileTensor,
    HygonMixQFp16TileTensor,
)

from chitu.optdep import sugon_mixQ4_kernels as hygon_mixq_kernels


@resolve_quant_defaults(WEIGHT_KWARGS["mixq"])
class MixQLinear(NativeLayoutMixin, QuantizedLinearBase):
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
        w_bits = self.weight_kwargs["w_bits"]
        a_bits = self.weight_kwargs["a_bits"]
        fp_features_num = self.weight_kwargs["fp_features_num"]
        assert fp_features_num % 128 == 0, "fp_features_num must be divisible by 128"
        assert w_bits in (4, 8), "w_bits must be either 4 or 8"

        # fp channel pad to 0
        quantized_in_features = in_features
        if w_bits == 4:
            assert (
                quantized_in_features % 2 == 0
            ), "For int4 packing, quantized features must be even"
            quantized_in_features //= 2

        self.w_bits = w_bits
        self.a_bits = a_bits
        self.fp_features_num = fp_features_num
        self.process_block_size = self.weight_kwargs["process_block_size"]
        self.quantized_in_features = quantized_in_features
        self.use_hygon = bool(bool(hygon_mixq_kernels))

        self.weight = torch.nn.Parameter(
            torch.zeros(
                self.out_features,
                in_features,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        self.fp_weight = torch.nn.Parameter(
            torch.zeros(
                self.out_features,
                self.fp_features_num,
            ),
            requires_grad=False,
        )
        self.fp_idx = torch.nn.Parameter(
            torch.zeros((self.fp_features_num), dtype=torch.int32), requires_grad=False
        )
        self.weight_scale = torch.nn.Parameter(
            torch.ones([self.out_features], dtype=torch.float32),
            requires_grad=False,
        )
        if has_bias:
            self.bias = torch.nn.Parameter(
                torch.zeros(
                    (self.out_features,),
                    dtype=torch.get_default_dtype(),
                ),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def init_native_layout(self):
        if self.w_bits == 4:
            self.apply_native_layout(
                self.weight, Packed4BitWeightAlongKContig, state_dict_convert=False
            )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = mixq_gemm(
            x,
            self.weight,
            self.weight_scale,
            self.fp_weight,
            self.fp_features_num,
            self.fp_idx,
            self.w_bits,
            self.a_bits,
            impl="hygon" if self.use_hygon else "triton",
        )
        if self.bias is not None:
            out += self.bias
        return out


class HygonMixQLinear(MixQLinear):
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
            in_features=in_features,
            out_features=out_features,
            has_bias=has_bias,
            weight_kwargs=weight_kwargs,
            act_kwargs=act_kwargs,
        )
        self.outliers_idx_grouped = torch.nn.Parameter(
            torch.zeros((self.fp_features_num + 1,), dtype=torch.int32),
            requires_grad=False,
        )
        self.outliers_idx_start = torch.nn.Parameter(
            torch.zeros((self.process_block_size + 1,), dtype=torch.int32),
            requires_grad=False,
        )

    def init_native_layout(self):
        super().init_native_layout()
        self.apply_native_layout(
            self.weight,
            HygonMixQIntTileTensor,
            weight_bits=self.w_bits,
        )
        self.apply_native_layout(self.fp_weight, HygonMixQFp16TileTensor)


if hygon_mixq_kernels:
    QuantizationRegistry.register_linear("mixq", "mixq", HygonMixQLinear)
else:
    QuantizationRegistry.register_linear("mixq", "mixq", MixQLinear)
