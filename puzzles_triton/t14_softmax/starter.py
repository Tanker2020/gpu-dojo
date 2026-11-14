# Puzzle T14 - Softmax
#
# For every row x, compute out[j] = exp(x[j] - max(x)) / sum_k exp(x[k] - max(x)).
# Subtracting the row maximum does not change the answer, but it keeps exp from
# overflowing. A row can be longer than a small block, and its last lanes hold no
# column, so the load mask must give them a value that cannot win the maximum.
import triton
import triton.language as tl


@triton.jit
def softmax_rows_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 8 lines): one program per row, a masked load with
    # other=-inf, the row maximum, exp(x - m), the row sum, and a masked store
    pass


def softmax_rows(out, in_, rows, cols):
    # FILL ME IN (roughly 3 lines): choose BLOCK_SIZE, the grid, and launch
    pass
