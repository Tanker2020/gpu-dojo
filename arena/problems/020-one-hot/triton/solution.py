import triton
import triton.language as tl


@triton.jit
def onehot_kernel(labels_ptr, out_ptr, n, c, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    mr = rows < n
    mc = cols < c
    lab = tl.load(labels_ptr + rows, mask=mr, other=-1)
    vals = (cols[None, :] == lab[:, None]).to(tl.float32)
    offs = rows[:, None].to(tl.int64) * c + cols[None, :].to(tl.int64)
    tl.store(out_ptr + offs, vals, mask=mr[:, None] & mc[None, :])


def solve(labels, out, N, C):
    BM, BN = 16, 128
    onehot_kernel[(triton.cdiv(C, BN), triton.cdiv(N, BM))](labels, out, N, C, BM=BM, BN=BN)
