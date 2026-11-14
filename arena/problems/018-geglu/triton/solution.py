import triton
import triton.language as tl


@triton.jit
def geglu_kernel(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    i64 = i.to(tl.int64)
    gate = tl.load(in_ptr + i64, mask=mask)
    value = tl.load(in_ptr + n + i64, mask=mask)
    z = 0.7978845608 * (gate + 0.044715 * gate * gate * gate)
    g = gate * tl.sigmoid(2.0 * z)
    tl.store(out_ptr + i64, g * value, mask=mask)


def solve(inp, out, N):
    BLOCK = 1024
    geglu_kernel[(triton.cdiv(N, BLOCK),)](inp, out, N, BLOCK=BLOCK)
