import triton
import triton.language as tl


@triton.jit
def transpose_kernel(in_ptr, out_ptr, rows, cols, BM: tl.constexpr, BN: tl.constexpr):
    r = tl.program_id(1) * BM + tl.arange(0, BM)
    c = tl.program_id(0) * BN + tl.arange(0, BN)
    mask = (r[:, None] < rows) & (c[None, :] < cols)
    in_offs = r[:, None].to(tl.int64) * cols + c[None, :].to(tl.int64)
    out_offs = c[None, :].to(tl.int64) * rows + r[:, None].to(tl.int64)
    v = tl.load(in_ptr + in_offs, mask=mask)
    tl.store(out_ptr + out_offs, v, mask=mask)


def solve(inp, out, rows, cols):
    BM, BN = 32, 32
    transpose_kernel[(triton.cdiv(cols, BN), triton.cdiv(rows, BM))](inp, out, rows, cols, BM=BM, BN=BN)
