# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32, round_bf16_to_fp32

# Column tiles per row. One program per whole row padded to a power of two
# masked off 37.5% of MiniMax-H3's 5376-wide rows; 2048-wide tiles run both
# kernels ~10% faster on H200 (elementwise, so the bytes are unchanged).
_MAX_BLOCK_N = 2048


def _row_tiles(hidden_size: int) -> tuple[int, int]:
    block_n = min(_MAX_BLOCK_N, triton.next_power_of_2(hidden_size))
    return block_n, triton.cdiv(hidden_size, block_n)


@triton.jit
def _indexed_scale_shift_bf16_kernel(
    output_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    shift = tl.load(
        shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0
    ).to(tl.float32)
    scale = tl.load(
        scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0
    ).to(tl.float32)

    one_plus_scale = round_bf16_to_fp32(1.0 + scale)
    scaled = round_bf16_to_fp32(x * one_plus_scale)
    tl.store(
        output_ptr + row * stride_x_row + columns,
        scaled + shift,
        mask=mask,
    )


@triton.jit
def _indexed_gate_bf16_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    gate = tl.load(
        gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0
    ).to(tl.float32)
    other = tl.load(
        other_ptr + row * stride_other_row + columns, mask=mask, other=0.0
    ).to(tl.float32)

    gated = round_bf16_to_fp32(gate * other)
    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + gated,
        mask=mask,
    )


def indexed_scale_shift_bf16_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    rows, hidden_size = x.shape
    if rows == 0:
        return x
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_scale_shift_bf16_kernel[(rows, tiles)](
        x,
        x,
        shift,
        scale,
        indices,
        hidden_size,
        x.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return x


def _indexed_gate_bf16(
    output: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    rows, hidden_size = x.shape
    if rows == 0:
        return output
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_gate_bf16_kernel[(rows, tiles)](
        output,
        x,
        gate,
        other,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return output


def indexed_gate_bf16_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return _indexed_gate_bf16(x, x, gate, other, indices)


def indexed_gate_bf16(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return _indexed_gate_bf16(torch.empty_like(x), x, gate, other, indices)


@triton.jit
def _indexed_gate_bf16_sum2_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    p0_ptr,
    p1_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_p0_row,
    stride_p1_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    gate = tl.load(
        gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0
    ).to(tl.float32)
    # The two TP partials, summed once at bf16 before the gate product. The
    # operand order is rank 0 then rank 1; a two-operand RNE add is commutative.
    p0 = tl.load(p0_ptr + row * stride_p0_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    p1 = tl.load(p1_ptr + row * stride_p1_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    other = round_bf16_to_fp32(p0 + p1)
    gated = round_bf16_to_fp32(gate * other)
    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + gated,
        mask=mask,
    )


def _can_indexed_gate_bf16_sum2(
    x: torch.Tensor,
    gate: torch.Tensor,
    partial0: torch.Tensor,
    partial1: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    hidden = x.shape[-1] if x.ndim == 2 else 0
    return (
        x.is_cuda
        and x.ndim == 2
        and x.is_contiguous()
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and partial0.dtype == partial1.dtype == torch.bfloat16
        and partial0.shape == partial1.shape == x.shape
        and partial0.is_contiguous()
        and partial1.is_contiguous()
        and partial0.device == partial1.device == x.device
        and gate.ndim == 2
        and gate.shape[1] == hidden
        and gate.stride(1) == 1
        and indices.ndim == 1
        and indices.numel() == x.shape[0]
        and not indices.dtype.is_floating_point
        and 0 < hidden <= 8192
    )


def _indexed_gate_bf16_sum2(
    output: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    partial0: torch.Tensor,
    partial1: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor | None:
    if not _can_indexed_gate_bf16_sum2(x, gate, partial0, partial1, indices):
        return None
    rows, hidden_size = x.shape
    if rows == 0:
        return output
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_gate_bf16_sum2_kernel[(rows, tiles)](
        output,
        x,
        gate,
        partial0,
        partial1,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        partial0.stride(0),
        partial1.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return output


def indexed_gate_bf16_sum2_(
    x: torch.Tensor,
    gate: torch.Tensor,
    partial0: torch.Tensor,
    partial1: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor | None:
    """In-place ``indexed_gate_bf16_`` whose ``other`` is ``round_bf16(p0 + p1)``.

    ``partial0`` is rank 0's row-parallel partial and ``partial1`` is rank 1's.
    None when the operands cannot take this kernel; the caller then adds the
    partials and runs the unfused gate. Empty rows return ``x`` unchanged.
    """
    if x.ndim == 2 and x.shape[0] == 0:
        return x
    return _indexed_gate_bf16_sum2(x, x, gate, partial0, partial1, indices)


def indexed_gate_bf16_sum2(
    x: torch.Tensor,
    gate: torch.Tensor,
    partial0: torch.Tensor,
    partial1: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor | None:
    """Out-of-place ``indexed_gate_bf16_sum2_``. None when the kernel cannot run."""
    if not _can_indexed_gate_bf16_sum2(x, gate, partial0, partial1, indices):
        return None
    if x.shape[0] == 0:
        return torch.empty_like(x)
    return _indexed_gate_bf16_sum2(
        torch.empty_like(x), x, gate, partial0, partial1, indices
    )


# FP32 modulation (serialized INT8 H3 keeps its AdaLN tables in FP32). Eager torch
# computes these in FP32 and rounds to BF16 once at the end; mul_rn_f32 keeps the
# product a separate rounding step so the following add cannot contract into an FMA.


@triton.jit
def _indexed_scale_shift_fp32_kernel(
    output_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    shift = tl.load(
        shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0
    )
    scale = tl.load(
        scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0
    )

    scaled = mul_rn_f32(x, 1.0 + scale)
    tl.store(output_ptr + row * stride_x_row + columns, scaled + shift, mask=mask)


@triton.jit
def _indexed_gate_fp32_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0)
    other = tl.load(
        other_ptr + row * stride_other_row + columns, mask=mask, other=0.0
    ).to(tl.float32)

    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + mul_rn_f32(gate, other),
        mask=mask,
    )


def indexed_scale_shift_fp32_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """In place: x = bf16(x * (1 + scale[idx]) + shift[idx]) with FP32 shift/scale."""
    rows, hidden_size = x.shape
    if rows == 0:
        return x
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_scale_shift_fp32_kernel[(rows, tiles)](
        x,
        x,
        shift,
        scale,
        indices,
        hidden_size,
        x.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return x


def _indexed_gate_fp32(
    output: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    rows, hidden_size = x.shape
    if rows == 0:
        return output
    block_n, tiles = _row_tiles(hidden_size)
    _indexed_gate_fp32_kernel[(rows, tiles)](
        output,
        x,
        gate,
        other,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return output


def indexed_gate_fp32_(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return _indexed_gate_fp32(x, x, gate, other, indices)


def indexed_gate_fp32(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return _indexed_gate_fp32(torch.empty_like(x), x, gate, other, indices)
