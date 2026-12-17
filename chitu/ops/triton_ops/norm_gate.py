# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import torch
from typing import Optional
import triton
import triton.language as tl
from chitu.ops.triton_ops.utils import to_triton_dtype, autotune_compat
import os
from chitu.device_type import is_muxi


def rms_norm_gate_triton(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    compute_dtype: torch.dtype,
    activation: str = "silu",
    out: Optional[torch.Tensor] = None,
):
    num_cols = x.shape[-1]
    num_rows = x.numel() // num_cols

    if out is None:
        out = torch.empty_like(x)
    x = x.view(num_rows, num_cols)
    out = out.view(num_rows, num_cols)
    gate_3d = (
        gate.ndim == 3
        and gate.shape[0] * gate.shape[1] == num_rows
        and gate.shape[2] == num_cols
        and gate.stride(2) == 1
    )
    if gate_3d:
        gate_batch_stride = gate.stride(0)
        gate_head_stride = gate.stride(1)
        heads = gate.shape[1]
    else:
        gate = gate.view(num_rows, num_cols)
        gate_batch_stride = 0
        gate_head_stride = gate.stride(-2)
        heads = 1
    assert weight.is_contiguous()

    # SPDX-SnippetBegin
    # SPDX-License-Identifier: Apache-2.0
    # SPDX-SnippetCopyrightText: 2025 unslothai
    # SDPX—SnippetName: calculate_settings from unsloth
    def calculate_settings(n):
        # reference: https://github.com/unslothai/unsloth/blob/fd753fed99ed5f10ef8a9b7139588d9de9ddecfb/unsloth/kernels/utils.py#L43

        MAX_FUSED_SIZE = 65536
        BLOCK_SIZE = triton.next_power_of_2(n)
        if BLOCK_SIZE > MAX_FUSED_SIZE:
            raise RuntimeError(
                f"Cannot launch Triton kernel since n = {n} exceeds "
                f"the recommended Triton blocksize = {MAX_FUSED_SIZE}."
            )

        num_warps = 4
        if BLOCK_SIZE >= 32768:
            num_warps = 32
        elif BLOCK_SIZE >= 8192:
            num_warps = 16
        elif BLOCK_SIZE >= 2048:
            num_warps = 8
        return BLOCK_SIZE, num_warps

    # SPDX-SnippetEnd

    BLOCK_SIZE, num_warps = calculate_settings(num_cols)
    # Short rows (e.g. a per-head norm over head_dim 128) are normalized several per
    # program: one program per 128-element row spends nearly all its time launching.
    BLOCK_ROWS = max(1, 4096 // BLOCK_SIZE)
    if gate_3d:
        max_gate_offset = (
            max(gate.shape[0] - 1, 0) * gate_batch_stride
            + max(gate.shape[1] - 1, 0) * gate_head_stride
        )
        max_row_stride = max(x.stride(-2), out.stride(-2))
    else:
        max_gate_offset = 0
        max_row_stride = max(x.stride(-2), out.stride(-2), gate_head_stride)
    use_i64 = (
        max(num_rows - 1, 0) * max_row_stride > 2**31 - 1 or max_gate_offset > 2**31 - 1
    )

    rms_norm_gate_kernel[(triton.cdiv(num_rows, BLOCK_ROWS),)](
        x,
        x.stride(-2),
        gate,
        gate_batch_stride,
        gate_head_stride,
        heads,
        weight,
        eps,
        out,
        out.stride(-2),
        num_rows,
        num_cols,
        compute_dtype=to_triton_dtype(compute_dtype),
        input_dtype=to_triton_dtype(x.dtype),
        ACTIVATION=activation,
        GATE_3D=gate_3d,
        BLOCK_SIZE=BLOCK_SIZE,
        BLOCK_ROWS=BLOCK_ROWS,
        USE_I64_OFFSET=use_i64,
    )
    return out.to(x.dtype)


rms_norm_configs = [
    triton.Config(
        {},
        num_warps=num_warps,
    )
    for num_warps in ([4, 8] if is_muxi() else [4, 8, 16])
]

if os.environ.get("CI_TESTS", "false") == "true":
    rms_norm_configs = [
        triton.Config(
            {},
            num_warps=8,
        )
    ]


@autotune_compat(
    configs=rms_norm_configs,
    key=[
        "Y_row_stride",
        "X_row_stride",
        "G_batch_stride",
        "G_head_stride",
        "HEADS",
        "GATE_3D",
        "compute_dtype",
        "input_dtype",
        "USE_I64_OFFSET",
    ],
)
@triton.jit
def rms_norm_gate_kernel(
    X_ptr,
    X_row_stride: tl.constexpr,
    G_ptr,
    G_batch_stride: tl.constexpr,
    G_head_stride: tl.constexpr,
    HEADS: tl.constexpr,
    W_ptr,
    eps: tl.constexpr,
    Y_ptr,
    Y_row_stride: tl.constexpr,
    n_rows,
    n_cols: tl.constexpr,
    compute_dtype: tl.constexpr,
    input_dtype: tl.constexpr,
    ACTIVATION: tl.constexpr,
    GATE_3D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    USE_I64_OFFSET: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_I64_OFFSET:
        pid = pid.to(tl.int64)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
    col_offsets = tl.arange(0, BLOCK_SIZE)[None, :]
    mask = (rows < n_rows) & (col_offsets < n_cols)

    # load
    row_X = tl.load(X_ptr + rows * X_row_stride + col_offsets, mask=mask, other=0.0).to(
        compute_dtype
    )
    row_W = tl.load(W_ptr + col_offsets, mask=col_offsets < n_cols, other=0.0)
    if GATE_3D:
        gate_rows = (rows // HEADS) * G_batch_stride + (rows % HEADS) * G_head_stride
    else:
        gate_rows = rows * G_head_stride
    row_G = tl.load(G_ptr + gate_rows + col_offsets, mask=mask, other=0.0).to(
        compute_dtype
    )

    # rmsnorm
    sq = row_X * row_X
    var = tl.sum(sq, axis=1)[:, None] / n_cols
    inv_var = tl.math.rsqrt(var + eps)

    normd_X = row_X * inv_var

    # apply weight
    weighted_X = row_W * normd_X.to(input_dtype)

    # gate
    sig_G = tl.sigmoid(row_G)
    if ACTIVATION == "silu":
        gate = row_G * sig_G
    elif ACTIVATION == "sigmoid":
        gate = sig_G
    else:
        raise ValueError(f"Unsupported activation: {ACTIVATION}")

    out = weighted_X * gate
    out = out.to(input_dtype)

    tl.store(Y_ptr + rows * Y_row_stride + col_offsets, out, mask=mask)
