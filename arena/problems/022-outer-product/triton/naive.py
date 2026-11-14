# This naive version is slower because each output element recomputes its row
# and column with division/modulo and loads u[i] and v[j] again, in tiny
# 64-element blocks. The solution loads a tile of u and v once and reuses both
# across the block.
import triton
import triton.language as tl


@triton.jit
def outer_flat_kernel(u_ptr, v_ptr, out_ptr, total, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < total
    i64 = i.to(tl.int64)
    row = i64 // n
    col = i64 % n
    u = tl.load(u_ptr + row, mask=mask, other=0.0)
    v = tl.load(v_ptr + col, mask=mask, other=0.0)
    tl.store(out_ptr + i64, u * v, mask=mask)


def solve(u, v, out, M, N):
    BLOCK = 64
    total = M * N
    outer_flat_kernel[(triton.cdiv(total, BLOCK),)](u, v, out, total, N, BLOCK=BLOCK)
