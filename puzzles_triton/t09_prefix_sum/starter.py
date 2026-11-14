# Puzzle T09 - Prefix sum
#
# out[i] = a[0] + ... + a[i], for an array longer than one block.
# Pass 1: every program scans its own block with tl.cumsum and writes the block total.
# Pass 2: one program scans the array of block totals into `scanned`.
# Pass 3: every program adds the total of all the blocks before it.
import torch
import triton
import triton.language as tl


@triton.jit
def scan_blocks_kernel(out_ptr, a_ptr, sums_ptr, n, n_blocks, WRITE_SUMS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 8 lines): masked load with other=0.0, tl.cumsum, masked store,
    # and, when WRITE_SUMS is true, the block total into sums_ptr
    pass


@triton.jit
def add_offsets_kernel(out_ptr, scanned_ptr, n, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 7 lines): reload the scanned block, load the total before it
    # from scanned_ptr (masked for program 0), add, store
    pass


def prefix_sum(out, a, n):
    # FILL ME IN (roughly 8 lines): BLOCK_SIZE, n_blocks, two scratch buffers with
    # torch.empty, the block scan, the scan of the totals, and the offsets
    pass
