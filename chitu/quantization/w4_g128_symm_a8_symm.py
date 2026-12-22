# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Mapping, Optional

import torch

from chitu.quantization.registry import QuantizationRegistry
from chitu.quantization.base import QuantizedLinearBase
from chitu.ops.quant import a8_per_token_act_quant, w4_g128_symm_a8_symm

from chitu.native_layout import (
    NativeLayoutMixin,
    Packed4BitWeightAlongKContig,
    HygonW4A8Int4TileTensor,
    HygonW4A8Int8TileTensor,
)


@QuantizationRegistry.register_linear("w4_g128_symm_a8_symm", "w4_g128_symm_a8_symm")
class HygonW4G128SymmA8Linear(NativeLayoutMixin, QuantizedLinearBase):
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

        self.group_size = 128

        assert self.in_features % 2 == 0, "in_features must be even for int4 packing"
        self.weight = torch.nn.Parameter(
            torch.zeros(
                self.out_features,
                self.in_features,
            ),
            requires_grad=False,
        )

        self.s2_scales = torch.nn.Parameter(
            torch.zeros(
                (
                    out_features,
                    in_features // self.group_size,
                ),
                dtype=torch.int8,
            ).contiguous(),
            requires_grad=False,
        )

        self.s1_scales = torch.nn.Parameter(
            torch.ones((out_features,), dtype=torch.float32).contiguous(),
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
        super().init_native_layout()
        self.apply_native_layout(
            self.weight, Packed4BitWeightAlongKContig, state_dict_convert=False
        )
        self.apply_native_layout(self.weight, HygonW4A8Int4TileTensor)
        self.apply_native_layout(self.s2_scales, HygonW4A8Int8TileTensor)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_x, act_scale = a8_per_token_act_quant(x, scale_dtype=torch.float32)

        out = w4_g128_symm_a8_symm(
            a=q_x,
            a_s=act_scale,
            b=self.weight,
            b_s=self.s1_scales,
            b_s2=self.s2_scales,
        ).view(*x.shape[:-1], -1)

        if self.bias is not None:
            out += self.bias

        return out
