# Puzzle T15 - Layer norm
#
# For every row: y[j] = (x[j] - mean) / sqrt(var + eps) * w[j] + b[j], where mean and
# var are taken over the row, var is biased (it divides by n_cols), and eps = 1e-5.
# One program handles one row. A row can be longer than BLOCK_SIZE, so the program
# walks over it in chunks. The lanes past n_cols must not enter the mean or the
# variance, even though they still take part in every tl.sum.
import triton
import triton.language as tl


@triton.jit
def layer_norm_kernel(out_ptr, x_ptr, w_ptr, b_ptr, n_rows, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 24 lines): three block-stride loops over the row
    #   1. add the values and divide by n_cols -> mean
    #   2. add (x - mean)^2 for real lanes only, divide by n_cols -> var
    #   3. store (x - mean) / sqrt(var + eps) * w + b for real lanes only
    pass


def layer_norm(out, x, w, b, rows, cols):
    # FILL ME IN (roughly 3 lines): choose BLOCK_SIZE, the grid, and launch
    pass
