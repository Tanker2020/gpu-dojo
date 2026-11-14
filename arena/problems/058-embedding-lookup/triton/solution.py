"""Embedding lookup (row gather).

ids is an int32 CUDA tensor of shape (T,); table is float32 (V, D); out is
float32 (T, D) and starts uninitialized. T, V and D are Python ints. ids[t] is
a row of table, or -1 for a padding token: a negative id produces an all-zero
row and must not read the table. Rows are contiguous; D can be 1 or an odd
number, so the last D tile needs a mask.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch indexing or gather may copy the rows on the host.
"""
import triton
import triton.language as tl


@triton.jit
def lookup_kernel(ids_ptr, table_ptr, out_ptr, T, D, BLOCK_D: tl.constexpr):
    t = tl.program_id(0)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < D
    token = tl.load(ids_ptr + t)
    row = tl.where(token >= 0, token, 0)          # never form an out-of-range pointer
    v = tl.load(table_ptr + row.to(tl.int64) * D + d, mask=mask & (token >= 0), other=0.0)
    tl.store(out_ptr + t.to(tl.int64) * D + d, v, mask=mask)


def solve(ids, table, out, T, V, D):
    BLOCK_D = 1024
    lookup_kernel[(T, triton.cdiv(D, BLOCK_D))](ids, table, out, T, D, BLOCK_D=BLOCK_D)
