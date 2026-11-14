"""2D inclusive integral image (prefix sum in both axes).

in is float32 (H, W), out is (H, W) and starts uninitialized. out[y,x] is the
sum of in[0..y, 0..x]. H,W <= 16,384 and H*W <= 20,000,000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def row_scan_kernel(in_ptr, out_ptr, w, BLOCK: tl.constexpr):
    # TODO: scan each row with tl.cumsum and carry between chunks.
    pass



@triton.jit
def col_scan_kernel(*args):
    # TODO
    pass

def solve(inp, out, H, W):
    BLOCK, BC = 1024, 64
    row_scan_kernel[(H,)](inp, out, W, BLOCK=BLOCK)
    col_scan_kernel[(triton.cdiv(W, BC),)](out, H, W, BC=BC)
