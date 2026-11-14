"""Transpose a rows x cols matrix.

input has rows*cols floats row-major; output has the same values with shape
(cols, rows): output[j*rows + i] = input[i*cols + j]. rows,cols <= 20,000
and rows*cols <= 100,000,000. Use 64-bit offsets.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def transpose_kernel(in_ptr, out_ptr, rows, cols, BM: tl.constexpr, BN: tl.constexpr):
    # TODO: load a BM x BN tile from the input, then store it with the row and
    # column offsets exchanged. Mask both axes; the matrices need not be square.
    pass


def solve(inp, out, rows, cols):
    BM, BN = 32, 32
    transpose_kernel[(triton.cdiv(cols, BN), triton.cdiv(rows, BM))](inp, out, rows, cols, BM=BM, BN=BN)
