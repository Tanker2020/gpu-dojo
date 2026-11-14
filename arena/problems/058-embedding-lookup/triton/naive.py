"""Embedding lookup (row gather).

ids is an int32 CUDA tensor of shape (T,); table is float32 (V, D); out is
float32 (T, D) and starts uninitialized. T, V and D are Python ints. ids[t] is
a row of table, or -1 for a padding token: a negative id produces an all-zero
row and must not read the table. Rows are contiguous; D can be 1 or an odd
number, so the last D tile needs a mask.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch indexing or gather may copy the rows on the host.
"""
# This naive version is slower because it treats the output as a flat array in
# 64-element blocks: it reloads the id and recomputes t = i // D, d = i % D for
# every element, and launches 16x more programs than the row-oriented solution.
import triton
import triton.language as tl


@triton.jit
def lookup_flat_kernel(ids_ptr, table_ptr, out_ptr, T, V, D, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < T * D
    t = offs // D
    d = offs % D
    token = tl.load(ids_ptr + t, mask=mask, other=-1)
    row = tl.where(token >= 0, token, 0)
    v = tl.load(table_ptr + row.to(tl.int64) * D + d, mask=mask & (token >= 0), other=0.0)
    tl.store(out_ptr + offs.to(tl.int64), v, mask=mask)


def solve(ids, table, out, T, V, D):
    BLOCK = 64
    lookup_flat_kernel[(triton.cdiv(T * D, BLOCK),)](ids, table, out, T, V, D, BLOCK=BLOCK)
