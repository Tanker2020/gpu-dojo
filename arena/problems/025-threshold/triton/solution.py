import triton
import triton.language as tl


@triton.jit
def threshold_kernel(image_ptr, out_ptr, t, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(image_ptr + i, mask=mask, other=0)
    tl.store(out_ptr + i, tl.where(v > t, 255, 0).to(tl.uint8), mask=mask)


def solve(image, out, T, N):
    BLOCK = 1024
    threshold_kernel[(triton.cdiv(N, BLOCK),)](image, out, T, N, BLOCK=BLOCK)
