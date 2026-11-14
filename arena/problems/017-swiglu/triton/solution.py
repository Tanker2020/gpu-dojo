import triton
import triton.language as tl


@triton.jit
def swiglu_kernel(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    i64 = i.to(tl.int64)
    gate = tl.load(in_ptr + i64, mask=mask)
    value = tl.load(in_ptr + n + i64, mask=mask)
    tl.store(out_ptr + i64, gate * tl.sigmoid(gate) * value, mask=mask)


def solve(inp, out, N):
    BLOCK = 1024
    swiglu_kernel[(triton.cdiv(N, BLOCK),)](inp, out, N, BLOCK=BLOCK)
