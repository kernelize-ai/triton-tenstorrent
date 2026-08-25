"""
Fused Softmax (tensor descriptors)
==================================

A row-wise softmax written against tensor descriptors rather than raw pointers.

The pointer-based tutorial (``02-fused-softmax.py``) computes a linear element
offset and leaves the backend to turn it into an address. That works on a linear
address space, but Tenstorrent DRAM buffers are *tilized*: the page is a 32x32
tile, so logical row ``r`` lives at row ``r % 32`` inside each of the
``ceil(N / 32)`` tiles of tile-row ``r / 32``. A linear element offset carries no
information about which tile holds it, and the lowering has nothing to
reconstruct that from.

A tensor descriptor keeps the shape and strides alongside the base address, so
``desc.load([row, col])`` lowers to a real (tile row, tile column) index. The
kernel below therefore works on a 2-D block of rows instead of a single row, and
reduces along ``axis=1``, which maps onto the hardware's row-wise tile reduce.
"""

import torch

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# The hardware tile. A descriptor block is measured in these, and a reduction
# along axis=1 reduces within a tile row.
TILE = 32


@triton.jit
def softmax_kernel(out_desc, in_desc, n_row_blocks, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Persistent over blocks of BLOCK_M rows: each program walks the row blocks
    # assigned to it, num_programs apart.
    block_start = tl.program_id(0)
    block_step = tl.num_programs(0)
    for row_block in tl.range(block_start, n_row_blocks, block_step):
        offs_m = row_block * BLOCK_M

        # One descriptor load brings in BLOCK_M rows by the full row width.
        rows = in_desc.load([offs_m, 0])

        # Reduce along the row (axis=1). keep_dims leaves a [BLOCK_M, 1] result
        # that broadcasts back across the row.
        rows_minus_max = rows - tl.max(rows, axis=1, keep_dims=True)
        numerator = tl.exp(rows_minus_max)
        denominator = tl.sum(numerator, axis=1, keep_dims=True)

        out_desc.store([offs_m, 0], numerator / denominator)


def softmax(x):
    n_rows, n_cols = x.shape

    # No masking: a descriptor block that overhangs the tensor reads whatever is
    # in memory rather than a fill value, which would poison the max and the
    # sum. Both dimensions therefore have to be whole tiles.
    assert n_rows % TILE == 0 and n_cols % TILE == 0, \
        f"shape {tuple(x.shape)} must be a multiple of the {TILE}x{TILE} tile in both dimensions"

    BLOCK_M = TILE
    BLOCK_N = n_cols
    n_row_blocks = n_rows // BLOCK_M

    y = torch.empty_like(x)

    block_shape = [BLOCK_M, BLOCK_N]
    in_desc = TensorDescriptor.from_tensor(x, block_shape)
    out_desc = TensorDescriptor.from_tensor(y, block_shape)

    # One program per row block, so num_programs == n_row_blocks and the
    # persistent loop above runs a single iteration per program.
    softmax_kernel[(n_row_blocks, 1, 1)](out_desc, in_desc, n_row_blocks, BLOCK_M, BLOCK_N, num_warps=1, num_stages=1)
    return y


torch.manual_seed(0)
x = torch.randn(256, 512, device=DEVICE)

# The pointer-based tutorial's shape check applies here too: if the device's RNG
# is not producing real data, softmax of a constant input is uniform and the
# comparison below cannot tell a correct kernel from a broken one.
assert x.min() != x.max(), f"input is constant ({x.min()}); torch.randn is not producing data on {DEVICE}"

y_triton = softmax(x)
y_torch = torch.softmax(x, axis=1)
assert torch.allclose(y_triton, y_torch), (y_triton, y_torch)
print("ok")
