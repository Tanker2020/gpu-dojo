# This naive version is slower because it uses small 128-byte blocks: a 100 MB
# image needs about 800,000 programs, and each program has only a few warps of
# work. The solution gives each program 1024 bytes.
import triton
import triton.language as tl


@triton.jit
def threshold_small_kernel(image_ptr, out_ptr, t, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(image_ptr + i, mask=mask, other=0)
    tl.store(out_ptr + i, tl.where(v > t, 255, 0).to(tl.uint8), mask=mask)


def solve(image, out, T, N):
    BLOCK = 128
    threshold_small_kernel[(triton.cdiv(N, BLOCK),)](image, out, T, N, BLOCK=BLOCK)
