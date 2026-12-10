# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional
import functools
import torch
from chitu.device_type import has_accelerator, is_ascend


class StaticTensor:
    """
    A tensor holder that is allocated only once

    This is useful for reducing the memory allocator overhead, and is required
    for input and output tensors of a CUDA graph.

    Initialize a `StaticTensor` with an initial tensor and/or the maximum buffer
    size (in number of elements). Then, use `.set()` and `.get()` to set and get
    the tensor. The tensor will NOT be reallocated during `.set()`.

    Args:
        tensor: The initial tensor to be stored. Defaults to an empty tensor.
        max_nelem: The maximum number of elements that the tensor can store.
            Defaults to the number of elements in the initial tensor.
        dtype: The data type of the tensor. Defaults to the data type of the
            initial tensor.
        device: The device of the tensor. Defaults to the device of the initial
            tensor.
        pin_memory: Whether to pin the memory of the tensor. Defaults to the
            pin memory status of the initial tensor, or False if no initial
            tensor is provided.
    """

    def __init__(
        self,
        tensor: Optional[torch.Tensor] = None,
        *,
        max_nelem: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device | str] = None,
        pin_memory: Optional[bool] = None,
    ):
        if max_nelem is None:
            if tensor is None:
                raise ValueError(f"max_nelem must be specified if tensor is None")
            max_nelem = tensor.numel()
        if dtype is None:
            if tensor is None:
                raise ValueError(f"dtype must be specified if tensor is None")
            dtype = tensor.dtype
        if device is None:
            if tensor is None:
                raise ValueError(f"device must be specified if tensor is None")
            device = tensor.device
        if pin_memory is None:
            if tensor is None:
                pin_memory = False
            else:
                pin_memory = tensor.is_pinned()

        if not has_accelerator():
            pin_memory = False
        self._buffer = torch.empty(
            max_nelem, dtype=dtype, device=device, pin_memory=pin_memory
        )
        self._cur_nelem = 0
        self._cur_shape: tuple[int] | torch.Size = (0,)
        # 写 list 时能否用 pinned host 中转。只有 CUDA 类加速卡可用。
        self._pin_staging = (
            torch.device(self._buffer.device).type == "cuda"
            and torch.cuda.is_available()
            and not is_ascend()
        )

        if tensor is not None:
            self.set(tensor)

    def set(self, tensor: torch.Tensor):
        """
        Set the tensor to be stored

        Args:
            tensor: The tensor to be stored
        """
        if tensor.numel() > self._buffer.numel():
            raise ValueError(
                f"The assigned tensor ({tensor.shape}) cannot be larger than the buffer ({self._buffer.shape})"
            )
        if tensor.dtype != self._buffer.dtype:
            raise ValueError(
                f"The assigned tensor ({tensor.dtype}) must have the same data type as the buffer ({self._buffer.dtype})"
            )
        if tensor.device != self._buffer.device:
            raise ValueError(
                f"The assigned tensor ({tensor.device}) must have the same device as the buffer ({self._buffer.device})"
            )
        self._buffer[: tensor.numel()].copy_(tensor.flatten())
        self._cur_nelem = tensor.numel()
        self._cur_shape = tensor.shape

    def set_from_host(self, host_tensor: torch.Tensor, *, non_blocking: bool = True):
        """把 host tensor 直接写入静态 buffer，避免额外的设备临时分配。

        只改变 buffer 内容，不改变 buffer 的设备。调用方应保证 source 是 host
        tensor；底层 ``copy_`` 支持 pinned 或普通 host memory。
        """
        nelem = host_tensor.numel()
        assert (
            host_tensor.device.type == "cpu"
        ), f"set_from_host expects a CPU tensor, got {host_tensor.device}"
        if nelem > self._buffer.numel():
            raise ValueError(
                f"The assigned tensor ({host_tensor.shape}) cannot be larger than "
                f"the buffer ({self._buffer.shape})"
            )
        if host_tensor.dtype != self._buffer.dtype:
            raise ValueError(
                f"The assigned tensor ({host_tensor.dtype}) must have the same data "
                f"type as the buffer ({self._buffer.dtype})"
            )
        if nelem > 0:
            self._buffer[:nelem].copy_(
                host_tensor.reshape(-1), non_blocking=non_blocking
            )
            from chitu.utils import bump_step_counter

            bump_step_counter("h2d_copies")
        self._cur_nelem = nelem
        self._cur_shape = host_tensor.shape

    def set_from_list(self, values, *, non_blocking: Optional[bool] = None):
        """把 Python list 或 numpy 数组写进 buffer，只做一次 HtoD 拷贝。

        host tensor 每次现分配。pinned 分配由 PyTorch 的 host allocator 缓存。
        异步拷贝的生命周期也由它用 stream event 保护，所以这里不维护 ring。
        ``non_blocking`` 为 None 时，目标是加速卡就用异步拷贝。
        """
        if self._pin_staging and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "StaticTensor.set_from_list must not run inside a CUDA graph "
                "capture: the graph would keep the pointer of a host tensor "
                "that is freed when this call returns"
            )
        host = torch.tensor(
            values, dtype=self._buffer.dtype, pin_memory=self._pin_staging
        )
        self.set_from_host(
            host,
            non_blocking=(
                self._buffer.device.type != "cpu"
                if non_blocking is None
                else non_blocking
            ),
        )

    def set_shape(self, shape):
        """
        Reset the shape and discard the current tensor
        """
        self._cur_nelem = functools.reduce(lambda x, y: x * y, shape, 1)
        self._cur_shape = shape
        if self._cur_nelem > self._buffer.numel():
            raise ValueError(
                f"The assigned shape ({shape}) cannot be larger than the buffer ({self._buffer.shape})"
            )

    def get(self) -> torch.Tensor:
        """
        Get the stored tensor

        Returns:
            The stored tensor
        """
        return self._buffer[: self._cur_nelem].reshape(self._cur_shape)
