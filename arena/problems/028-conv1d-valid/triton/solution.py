import triton
import triton.language as tl


@triton.jit
def conv1d_kernel(input_ptr, kernel_ptr, out_ptr, n, k, BO: tl.constexpr, BK: tl.constexpr):
    out_idx = tl.program_id(0) * BO + tl.arange(0, BO)
    length = n - k + 1
    acc = tl.zeros((BO,), tl.float32)
    for k0 in range(0, k, BK):
        taps = k0 + tl.arange(0, BK)
        mask = ((out_idx[:, None] < length) & (taps[None, :] < k)
                & (out_idx[:, None] + taps[None, :] < n))
        x = tl.load(input_ptr + out_idx[:, None].to(tl.int64) + taps[None, :].to(tl.int64),
                    mask=mask, other=0.0)
        w = tl.load(kernel_ptr + taps, mask=taps < k, other=0.0)
        acc += tl.sum(x * w[None, :], axis=1)
    tl.store(out_ptr + out_idx, acc, mask=out_idx < length)


def solve(inp, kernel, out, N, K):
    BO, BK = 64, 32
    conv1d_kernel[(triton.cdiv(N - K + 1, BO),)](inp, kernel, out, N, K, BO=BO, BK=BK)
