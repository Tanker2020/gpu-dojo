# This naive version is slower because one program owns a coarse output chunk:
# it binary-searches the chunk's merge partition, then merges every output
# scalar-by-scalar. The solution ranks every output in parallel.
import triton
import triton.language as tl


@triton.jit
def merge_chunk_kernel(a_ptr, b_ptr, out_ptr, n, m, total, CHUNK: tl.constexpr):
    d0 = tl.program_id(0) * CHUNK
    d1 = tl.minimum(d0 + CHUNK, total)
    lo = tl.maximum(0, d0 - m)
    hi = tl.minimum(d0, n)
    while lo < hi:
        mid = (lo + hi) // 2
        av = tl.load(a_ptr + mid)
        bv = tl.load(b_ptr + d0 - mid - 1)
        if av <= bv:
            lo = mid + 1
        else:
            hi = mid
    i = lo
    j = d0 - i
    k = d0
    while k < d1:
        av = tl.load(a_ptr + i, mask=i < n, other=float("inf"))
        bv = tl.load(b_ptr + j, mask=j < m, other=float("inf"))
        take = av <= bv
        tl.store(out_ptr + k, tl.where(take, av, bv))
        i += take.to(tl.int32)
        j += (1 - take.to(tl.int32))
        k += 1


def solve(A, B, out, n, m):
    CHUNK = 16384
    merge_chunk_kernel[(triton.cdiv(n + m, CHUNK),)](A, B, out, n, m, n + m, CHUNK=CHUNK)
