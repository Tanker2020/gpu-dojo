import triton
import triton.language as tl


@triton.jit
def dequant_kernel(packed_ptr, scales_ptr, out_ptr, n, g, BLOCK: tl.constexpr):
    word = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    i0 = word * 8
    mask = i0 < n
    base = word * 4
    shifts = tl.arange(0, 4) * 8
    byte_idx = base[:, None] + tl.arange(0, 4)[None, :]
    b = tl.load(packed_ptr + byte_idx, mask=byte_idx < (n + 1) // 2, other=0).to(tl.uint32)
    word32 = tl.sum(b << shifts[None, :], axis=1)
    k = tl.arange(0, 8)
    q = ((word32[:, None] >> (4 * k[None, :])) & 15).to(tl.int32) - 8
    idx = i0[:, None] + k[None, :]
    scale = tl.load(scales_ptr + idx // g, mask=idx < n, other=0.0)
    tl.store(out_ptr + idx, q.to(tl.float32) * scale, mask=idx < n)


def solve(packed, scales, out, N, G):
    BLOCK = 1024
    dequant_kernel[(triton.cdiv((N + 7) // 8, BLOCK),)](packed, scales, out, N, G, BLOCK=BLOCK)
