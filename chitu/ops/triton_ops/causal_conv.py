# SPDX-FileCopyrightText: 2025 Qingcheng.AI
#
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def causal_conv1d_update_kernel(
    this_ptr,
    old_ptr,
    new_ptr,
    weight_ptr,
    out_ptr,
    bsz,
    hidden_size,
    state_len,
    stride_this_b,
    stride_this_h,
    stride_old_b,
    stride_old_h,
    stride_old_s,
    stride_new_b,
    stride_new_h,
    stride_new_s,
    stride_weight_h,
    stride_weight_s,
    stride_out_b,
    stride_out_h,
    BLOCK_SIZE_B: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    STATE_LEN: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    # get offsets ans mask
    b_start = pid_b * BLOCK_SIZE_B
    h_start = pid_h * BLOCK_SIZE_H
    b_offsets = b_start + tl.arange(0, BLOCK_SIZE_B)
    h_offsets = h_start + tl.arange(0, BLOCK_SIZE_H)
    s_offsets = tl.arange(0, STATE_LEN)

    b_mask = b_offsets < bsz
    h_mask = h_offsets < hidden_size

    # load old_states and this_states
    old_ptrs = (
        old_ptr
        + b_offsets[:, None, None] * stride_old_b
        + h_offsets[None, :, None] * stride_old_h
        + (s_offsets[None, None, :] + 1) * stride_old_s
    )
    old_mask = (
        b_mask[:, None, None]
        & h_mask[None, :, None]
        & (s_offsets[None, None, :] < state_len - 1)
    )

    this_ptrs = (
        this_ptr
        + b_offsets[:, None] * stride_this_b
        + h_offsets[None, :] * stride_this_h
    )
    this_mask = b_mask[:, None] & h_mask[None, :]

    weight_ptrs = (
        weight_ptr
        + h_offsets[:, None] * stride_weight_h
        + s_offsets[None, :] * stride_weight_s
    )
    weight_mask = h_mask[:, None] & (s_offsets[None, :] < state_len)

    old_values = tl.load(
        old_ptrs, mask=old_mask, other=0.0
    )  # (bsz,hidden_size,state_len-1)
    this_values = tl.load(this_ptrs, mask=this_mask, other=0.0)[
        :, :, None
    ]  # (bsz,hiden_size,1)
    weight_values = tl.load(weight_ptrs, mask=weight_mask, other=0.0)[
        None, :, :
    ]  # (1, hidden_size,state_len)
    this_dtype = this_values.dtype

    # 'cat' old and this into new. The new state keeps the old state's dtype.
    is_last = s_offsets[None, None, :] == state_len - 1
    new_values = tl.where(
        is_last, this_values.to(old_values.dtype), old_values
    )  # (bsz,hidden_size,state_len)

    # apply conv1d and silu
    # raise compute_type to float32 to reduce error of product and sum operations.
    products = new_values.to(tl.float32) * weight_values.to(
        tl.float32
    )  # (bsz,hidden_size,state_len)
    results = tl.sum(products, axis=2)  # (bs,hidden_size)
    sigmoid_results = tl.sigmoid(results)
    out_values = results * sigmoid_results

    # store out_valus and new_values
    out_ptrs = (
        out_ptr + b_offsets[:, None] * stride_out_b + h_offsets[None, :] * stride_out_h
    )

    new_ptrs = (
        new_ptr
        + b_offsets[:, None, None] * stride_new_b
        + h_offsets[None, :, None] * stride_new_h
        + s_offsets[None, None, :] * stride_new_s
    )
    new_mask = (
        b_mask[:, None, None]
        & h_mask[None, :, None]
        & (s_offsets[None, None, :] < state_len)
    )

    tl.store(out_ptrs, out_values.to(this_dtype), mask=this_mask)
    tl.store(new_ptrs, new_values, mask=new_mask)


def causal_conv1d_update_triton(
    this_hidden_states: torch.Tensor,
    old_hidden_states: torch.Tensor,
    weight: torch.Tensor,
):
    """
    Triton implementation of causal_conv1d_update.
    Args:
        this_hidden_states: [bsz, hidden_size]
        old_hidden_states: [bsz, hidden_size, state_len]
        weight: [hidden_size, 1, state_len]
    Returns:
        out: [bsz, hidden_size]
        new_hidden_states: [bsz, hidden_size, state_len]
    """

    # Check shape

    assert (
        this_hidden_states.stride()[-1] == 1
    ), f"The last dim of this_hidden_states should be continuous"
    assert (
        old_hidden_states.stride()[-1] == 1
    ), f"The last dim of old_hidden_states should be continuous"
    assert weight.is_contiguous(), f"weight should be contiguous"

    bsz, hidden_size = this_hidden_states.shape
    state_len = old_hidden_states.shape[-1]

    assert weight.shape == (
        hidden_size,
        1,
        state_len,
    ), f"weight shape mismatch: expected ({hidden_size}, 1, {state_len}), got {weight.shape}"

    # allocate output
    out = torch.empty_like(this_hidden_states)

    # allocate new_hidden_states in the old state's dtype (not the weight dtype).
    new_hidden_states = torch.empty(
        [bsz, hidden_size, state_len],
        device=old_hidden_states.device,
        dtype=old_hidden_states.dtype,
    )

    # weight.shape: [hidden_size, 1, state_len] -> [hidden_size, state_len]
    weight_squeezed = weight.squeeze(1)

    # Calculate strides
    stride_this_b, stride_this_h = this_hidden_states.stride()
    stride_old_b, stride_old_h, stride_old_s = old_hidden_states.stride()
    stride_new_b, stride_new_h, stride_new_s = new_hidden_states.stride()
    stride_weight_h, stride_weight_s = weight_squeezed.stride()
    stride_out_b, stride_out_h = out.stride()

    # grid
    STATE_LEN = triton.next_power_of_2(state_len)
    BLOCK_SIZE_B = 16
    BLOCK_SIZE_H = 256

    grid = (triton.cdiv(bsz, BLOCK_SIZE_B), triton.cdiv(hidden_size, BLOCK_SIZE_H))

    causal_conv1d_update_kernel[grid](
        this_hidden_states,
        old_hidden_states,
        new_hidden_states,
        weight_squeezed,
        out,
        bsz,
        hidden_size,
        state_len,
        stride_this_b,
        stride_this_h,
        stride_old_b,
        stride_old_h,
        stride_old_s,
        stride_new_b,
        stride_new_h,
        stride_new_s,
        stride_weight_h,
        stride_weight_s,
        stride_out_b,
        stride_out_h,
        BLOCK_SIZE_B,
        BLOCK_SIZE_H,
        STATE_LEN,
    )

    return out, new_hidden_states


@triton.jit
def causal_conv1d_update_all_state_kernel(
    this_ptr,
    old_ptr,
    weight_ptr,
    out_ptr,
    new_ptr,
    hidden_size,
    stride_this_b,
    stride_this_t,
    stride_this_h,
    stride_old_b,
    stride_old_h,
    stride_old_w,
    stride_weight_h,
    stride_weight_w,
    stride_out_b,
    stride_out_t,
    stride_out_h,
    stride_new_b,
    stride_new_t,
    stride_new_h,
    stride_new_w,
    BLOCK_H: tl.constexpr,
    T: tl.constexpr,
    W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    h_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offsets < hidden_size

    old_base = old_ptr + pid_b * stride_old_b + h_offsets * stride_old_h
    this_base = this_ptr + pid_b * stride_this_b + h_offsets * stride_this_h
    out_base = out_ptr + pid_b * stride_out_b + h_offsets * stride_out_h
    new_base = new_ptr + pid_b * stride_new_b + h_offsets * stride_new_h
    weight_base = weight_ptr + h_offsets * stride_weight_h

    out_dtype = this_ptr.dtype.element_ty
    state_dtype = old_ptr.dtype.element_ty

    for t in range(T):
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in range(W):
            pos = 1 + t + k
            if pos < W:
                value = tl.load(old_base + pos * stride_old_w, mask=h_mask, other=0.0)
            else:
                value = tl.load(
                    this_base + (pos - W) * stride_this_t,
                    mask=h_mask,
                    other=0.0,
                )
            weight_value = tl.load(
                weight_base + k * stride_weight_w, mask=h_mask, other=0.0
            )
            acc += value.to(tl.float32) * weight_value.to(tl.float32)
            tl.store(
                new_base + t * stride_new_t + k * stride_new_w,
                value.to(state_dtype),
                mask=h_mask,
            )
        output = acc * tl.sigmoid(acc)
        tl.store(
            out_base + t * stride_out_t,
            output.to(out_dtype),
            mask=h_mask,
        )


def causal_conv1d_update_all_state_triton(
    this_hidden_states: torch.Tensor,
    old_hidden_states: torch.Tensor,
    weight: torch.Tensor,
):
    """Triton implementation of causal_conv1d_update_all_state."""
    assert this_hidden_states.ndim == 3
    assert old_hidden_states.ndim == 3
    assert this_hidden_states.stride()[-1] == 1
    assert old_hidden_states.stride()[-1] == 1
    assert weight.is_contiguous()

    batch_size, num_tokens, hidden_size = this_hidden_states.shape
    state_len = old_hidden_states.shape[-1]
    assert old_hidden_states.shape == (batch_size, hidden_size, state_len)
    assert weight.shape == (hidden_size, 1, state_len)
    assert state_len > 0

    out = torch.empty(
        (batch_size, num_tokens, hidden_size),
        dtype=this_hidden_states.dtype,
        device=this_hidden_states.device,
    )
    new_hidden_states = torch.empty(
        (batch_size, num_tokens, hidden_size, state_len),
        dtype=old_hidden_states.dtype,
        device=old_hidden_states.device,
    )
    if batch_size == 0 or num_tokens == 0 or hidden_size == 0:
        return out, new_hidden_states

    stride_this_b, stride_this_t, stride_this_h = this_hidden_states.stride()
    stride_old_b, stride_old_h, stride_old_w = old_hidden_states.stride()
    weight_2d = weight.squeeze(1)
    stride_weight_h, stride_weight_w = weight_2d.stride()
    stride_out_b, stride_out_t, stride_out_h = out.stride()
    stride_new_b, stride_new_t, stride_new_h, stride_new_w = new_hidden_states.stride()

    BLOCK_H = 256
    grid = (batch_size, triton.cdiv(hidden_size, BLOCK_H))
    causal_conv1d_update_all_state_kernel[grid](
        this_hidden_states,
        old_hidden_states,
        weight_2d,
        out,
        new_hidden_states,
        hidden_size,
        stride_this_b,
        stride_this_t,
        stride_this_h,
        stride_old_b,
        stride_old_h,
        stride_old_w,
        stride_weight_h,
        stride_weight_w,
        stride_out_b,
        stride_out_t,
        stride_out_h,
        stride_new_b,
        stride_new_t,
        stride_new_h,
        stride_new_w,
        BLOCK_H,
        T=num_tokens,  # pyrefly: ignore[bad-argument-type]
        W=state_len,  # pyrefly: ignore[bad-argument-type]
    )
    return out, new_hidden_states


@triton.jit
def causal_conv1d_update_gcu_b1_inplace_kernel(
    this_ptr,
    state_ptr,
    weight_ptr,
    out_ptr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Exact 4-tap (conv state width 4), B=1 (one sequence) decode kernel.

    Qwen3-Next decode calls this op once per layer with one new token. The
    generic kernel's 16-way batch lane and per-step state allocation are wasted
    for that shape. This kernel updates the 4-token state in place and keeps
    the generic kernel's BF16/FP32 reduction boundary.
    """
    h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    taps = tl.arange(0, 4)
    mask = h < HIDDEN_SIZE
    state_offsets = h[:, None] * 4 + taps[None, :]
    shifted_offsets = h[:, None] * 4 + (taps[None, :] + 1)

    shifted = tl.load(
        state_ptr + shifted_offsets,
        mask=mask[:, None] & (taps[None, :] < 3),
        other=0.0,
    )
    current = tl.load(this_ptr + h, mask=mask, other=0.0)
    weight = tl.load(weight_ptr + state_offsets, mask=mask[:, None], other=0.0)
    new_state = tl.where(taps[None, :] == 3, current[:, None], shifted).to(weight.dtype)
    result = tl.sum(new_state.to(tl.float32) * weight, axis=1)
    output = result * tl.sigmoid(result)

    tl.store(out_ptr + h, output.to(current.dtype), mask=mask)
    tl.store(state_ptr + state_offsets, new_state, mask=mask[:, None])


def causal_conv1d_update_gcu_b1_inplace(
    this_hidden_states: torch.Tensor,
    old_hidden_states: torch.Tensor,
    weight: torch.Tensor,
):
    """B=1 Qwen3-Next decode with an explicitly permitted state mutation."""
    if tuple(this_hidden_states.shape) != (1, 10240):
        raise ValueError(f"unexpected input shape {tuple(this_hidden_states.shape)}")
    if tuple(old_hidden_states.shape) != (1, 10240, 4):
        raise ValueError(f"unexpected state shape {tuple(old_hidden_states.shape)}")
    if tuple(weight.shape) != (10240, 1, 4):
        raise ValueError(f"unexpected weight shape {tuple(weight.shape)}")
    if not (
        this_hidden_states.dtype == torch.bfloat16
        and old_hidden_states.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        raise ValueError("input/state/weight must be BF16")
    if not (
        this_hidden_states.device.type == "gcu"
        and this_hidden_states.device == old_hidden_states.device
        and this_hidden_states.device == weight.device
    ):
        raise ValueError("input/state/weight must be colocated GCU tensors")
    if not (
        this_hidden_states.is_contiguous()
        and old_hidden_states.is_contiguous()
        and weight.is_contiguous()
    ):
        raise ValueError("input/state/weight must be contiguous")

    out = torch.empty_like(this_hidden_states)
    causal_conv1d_update_gcu_b1_inplace_kernel[(40,)](
        this_hidden_states,
        old_hidden_states,
        weight,
        out,
        HIDDEN_SIZE=10240,
        BLOCK_H=256,
        num_warps=4,
        num_stages=3,
    )
    return out, old_hidden_states


@triton.jit
def causal_conv1d_prefill_kernel(
    inputs_ptr,
    old_state_ptr,
    weight_ptr,
    prefix_lens,
    outputs_ptr,
    new_state_ptr,
    total_len,
    hidden_size,
    conv_kernel_size,
    bs,
    stride_in_l,
    stride_in_h,
    stride_w_h,
    stride_w_k,
    stride_out_l,
    stride_out_h,
    stride_ocs_b,
    stride_ocs_h,
    stride_ocs_k,
    stride_ncs_b,
    stride_ncs_h,
    stride_ncs_k,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    # get sequence info
    seq_start = tl.load(prefix_lens + pid_b)
    seq_end = tl.load(prefix_lens + pid_b + 1)
    seq_len = seq_end - seq_start

    # hidden_size block
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden_size

    input_dtype = inputs_ptr.dtype.element_ty

    # Process each position in the sequence
    for pos in range(seq_len):
        # pos: output position
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for k in range(conv_kernel_size):
            inp_pos = pos - conv_kernel_size + 1 + k  # Input position

            if inp_pos >= 0 and inp_pos < seq_len:
                # Load input
                inp_idx = seq_start + inp_pos
                inp_ptrs = inputs_ptr + inp_idx * stride_in_l + h_offs * stride_in_h
                inp_vals = tl.load(inp_ptrs, mask=h_mask, other=0.0).to(tl.float32)

                # Load weight
                weight_ptrs = weight_ptr + h_offs * stride_w_h + k * stride_w_k
                weight_vals = tl.load(weight_ptrs, mask=h_mask, other=0.0).to(
                    tl.float32
                )

                # Accumulate
                acc += inp_vals * weight_vals

            elif inp_pos < 0:
                # Load padding(old conv state)
                inp_idx = conv_kernel_size + inp_pos
                inp_ptrs = (
                    old_state_ptr
                    + pid_b * stride_ocs_b
                    + h_offs * stride_ocs_h
                    + inp_idx * stride_ocs_k
                )
                inp_vals = tl.load(inp_ptrs, mask=h_mask, other=0.0).to(tl.float32)

                # Load weight
                weight_ptrs = weight_ptr + h_offs * stride_w_h + k * stride_w_k
                weight_vals = tl.load(weight_ptrs, mask=h_mask, other=0.0).to(
                    tl.float32
                )

                # Accumulate
                acc += inp_vals * weight_vals

        # Apply silu
        sigmoid_acc = tl.sigmoid(acc)
        output = acc * sigmoid_acc

        # Store output
        out_idx = seq_start + pos
        out_ptrs = outputs_ptr + out_idx * stride_out_l + h_offs * stride_out_h
        tl.store(out_ptrs, output.to(input_dtype), mask=h_mask)

    # Store conv_state
    for k in range(conv_kernel_size):
        inp_pos = seq_len - conv_kernel_size + k

        if inp_pos >= 0:
            # Load from input
            inp_idx = seq_start + inp_pos
            inp_ptrs = inputs_ptr + inp_idx * stride_in_l + h_offs * stride_in_h
            state_vals = tl.load(inp_ptrs, mask=h_mask, other=0.0)
        else:
            ocs_ptrs = (
                old_state_ptr
                + pid_b * stride_ocs_b
                + h_offs * stride_ocs_h
                + (conv_kernel_size + inp_pos) * stride_ocs_k
            )
            state_vals = tl.load(ocs_ptrs, mask=h_mask, other=0.0)

        # Store conv state
        ncs_ptrs = (
            new_state_ptr
            + pid_b * stride_ncs_b
            + h_offs * stride_ncs_h
            + k * stride_ncs_k
        )
        tl.store(ncs_ptrs, state_vals, mask=h_mask)


def causal_conv1d_prefill_triton(
    inputs: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    prefix_lens: torch.Tensor,
    state_checkpoints=None,
    checkpoint_cu_starts=None,
    checkpoint_every_n_tokens: int = 0,
    seq_len_list=None,
):
    assert (
        checkpoint_every_n_tokens == 0
        and state_checkpoints is None
        and checkpoint_cu_starts is None
    ), (
        "causal_conv1d_prefill with checkpoints is not supported by the triton "
        "impl yet"
    )
    total_len, hidden_size = inputs.shape
    conv_kernel_size = weight.shape[2]
    bsz = prefix_lens.shape[0] - 1
    assert conv_state.shape == (bsz, hidden_size, conv_kernel_size)

    # Allocate outputs
    outputs = torch.empty_like(inputs)
    new_conv_state = torch.zeros(
        bsz, hidden_size, conv_kernel_size, dtype=inputs.dtype, device=inputs.device
    )

    weight_2d = weight.squeeze(1)  # (hidden_size, conv_kernel_size)

    # Get strides
    stride_in_l, stride_in_h = inputs.stride()
    stride_w_h, stride_w_k = weight_2d.stride()
    stride_out_l, stride_out_h = outputs.stride()
    stride_new_state_b, stride_new_state_h, stride_new_state_k = new_conv_state.stride()
    stride_old_state_b, stride_old_state_h, stride_old_state_k = conv_state.stride()

    BLOCK_H = 256
    grid = (bsz, triton.cdiv(hidden_size, BLOCK_H))

    causal_conv1d_prefill_kernel[grid](
        inputs,
        conv_state,
        weight_2d,
        prefix_lens,
        outputs,
        new_conv_state,
        total_len,
        hidden_size,
        conv_kernel_size,
        bsz,
        stride_in_l,
        stride_in_h,
        stride_w_h,
        stride_w_k,
        stride_out_l,
        stride_out_h,
        stride_old_state_b,
        stride_old_state_h,
        stride_old_state_k,
        stride_new_state_b,
        stride_new_state_h,
        stride_new_state_k,
        BLOCK_H,
    )

    return outputs, new_conv_state


@triton.jit
def _causal_conv1d_state_snapshots_kernel(
    inputs,
    old_state,
    prefix_lens,
    final_state,
    checkpoints,
    checkpoint_cu_starts,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    stride_in_t: tl.constexpr,
    stride_in_h: tl.constexpr,
    stride_old_b: tl.constexpr,
    stride_old_h: tl.constexpr,
    stride_old_w: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    seq = tl.program_id(0)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    mask = (h[:, None] < H) & (w[None, :] < W)
    bos = tl.load(prefix_lens + seq)
    length = tl.load(prefix_lens + seq + 1) - bos
    old_base = old_state + seq * stride_old_b + h[:, None] * stride_old_h
    offset = length - W + w[None, :]
    old = tl.load(
        old_base + (W + offset) * stride_old_w,
        mask=mask & (offset < 0),
        other=0,
    )
    new = tl.load(
        inputs + (bos + offset) * stride_in_t + h[:, None] * stride_in_h,
        mask=mask & (offset >= 0),
        other=0,
    )
    tl.store(
        final_state + (seq * H + h[:, None]) * W + w[None, :],
        tl.where(offset >= 0, new, old),
        mask=mask,
    )
    if C > 0:
        first = tl.load(checkpoint_cu_starts + seq)
        for i in range(length // C):
            offset = (i + 1) * C - W + w[None, :]
            old = tl.load(
                old_base + (W + offset) * stride_old_w,
                mask=mask & (offset < 0),
                other=0,
            )
            new = tl.load(
                inputs + (bos + offset) * stride_in_t + h[:, None] * stride_in_h,
                mask=mask & (offset >= 0),
                other=0,
            )
            tl.store(
                checkpoints + ((first + i) * H + h[:, None]) * W + w[None, :],
                tl.where(offset >= 0, new, old),
                mask=mask,
            )


def causal_conv1d_state_snapshots_triton(
    inputs,
    conv_state,
    prefix_lens,
    state_checkpoints=None,
    checkpoint_cu_starts=None,
    checkpoint_every_n_tokens=0,
):
    """Gather full-width raw-input windows; never mutate input/cache state."""
    bsz, hidden_size, width = conv_state.shape
    final_state = torch.empty(
        conv_state.shape, device=conv_state.device, dtype=conv_state.dtype
    )
    if bsz:
        _causal_conv1d_state_snapshots_kernel[(bsz, triton.cdiv(hidden_size, 128))](
            inputs,
            conv_state,
            prefix_lens,
            final_state,
            state_checkpoints,
            checkpoint_cu_starts,
            H=hidden_size,
            W=width,
            C=checkpoint_every_n_tokens,
            stride_in_t=inputs.stride(0),
            stride_in_h=inputs.stride(1),
            stride_old_b=conv_state.stride(0),
            stride_old_h=conv_state.stride(1),
            stride_old_w=conv_state.stride(2),
            BLOCK_H=128,
            BLOCK_W=triton.next_power_of_2(width),
        )
    return final_state
