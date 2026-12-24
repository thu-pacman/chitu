# SPDX-FileCopyrightText: 2026 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

"""Storage formats of activation scales.

An activation scale's *mathematical* semantics (e.g. blockfp8: one scale per
128-element K-group, optionally rounded to a power of two) is described by the
quantization config. Its *storage* is an implementation decision derived from
that semantics plus platform and consumer facts, and is never configured.

This module is the single authority for identifying a scale tensor's storage:
`classify_act_scale` validates the tensor and reports its format. Producers
emit one of these formats; consumers assert the format they can read.

For reference, the weight-side scales use their own storage variants
(FP32 or UE8M0 bytes in the checkpoint format, `NativeLayoutTensor` layouts at
runtime); see `chitu.blockfp8_shape` and `chitu.native_layout`.
"""

import enum

import torch


class ActScaleFormat(enum.Enum):
    """Storage format of an activation scale tensor."""

    FLOAT32 = "float32"
    """Plain FP32 scales, shaped ``[rows, k / scale_block_size]``.

    The universally consumable format: every kernel family reads it."""

    PACKED_UE8M0 = "packed_ue8m0"
    """DeepGEMM's packed UE8M0 scales: ``int32`` elements, each holding four
    UE8M0 exponent bytes (one per 128-element K-group), shaped
    ``[rows, ceil(k / 512)]``. Requires power-of-two scale values. Two memory
    layouts occur:

    - MN-major, TMA-aligned (strides ``(1, ceil(rows / 4) * 4)``): what the
      quantization kernels emit, what the expert-block scatter produces, what
      DeepEP low-latency dispatch returns, and the only layout DeepGEMM
      consumes directly.
    - row-major contiguous: what DeepEP normal dispatch returns (a transport
      intermediate; the expert-block scatter re-rows it into the MN-major
      layout).
    """


def classify_act_scale(scale: torch.Tensor) -> ActScaleFormat:
    """Identify and structurally validate an activation scale tensor.

    Returns the tensor's `ActScaleFormat`, raising `TypeError` for tensors
    that are neither a valid FP32 scale nor a valid packed-UE8M0 scale. The
    MN-major TMA alignment of a packed scale is *not* checked here: only
    DeepGEMM consumes that layout directly, and its own ``check_sf_layout``
    already validates it systematically.
    """
    if scale.dim() not in (2, 3):
        raise TypeError(
            f"An act scale must be 2-D (or 3-D per-expert), but got {scale.dim()}-D"
        )
    if scale.dtype == torch.float32:
        return ActScaleFormat.FLOAT32
    if scale.dtype == torch.int32:
        return ActScaleFormat.PACKED_UE8M0
    raise TypeError(
        f"An act scale must be stored as FP32 or as packed-UE8M0 int32, "
        f"but got dtype {scale.dtype}"
    )
