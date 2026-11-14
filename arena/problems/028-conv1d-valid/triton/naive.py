# This naive version is slower because one program computes one output and
# walks the filter taps with scalar loads, so the input is reloaded for every
# output and the launch has very little work per program.
import triton
import triton.language as tl


@triton.jit
def conv_one_output_kernel(input_ptr, kernel_ptr, out_ptr, n, k):
    i = tl.program_id(0)
    acc = 0.0
    for j in range(0, k):
        acc += tl.load(input_ptr + i.to(tl.int64) + j) * tl.load(kernel_ptr + j)
    tl.store(out_ptr + i, acc)


def solve(inp, kernel, out, N, K):
    conv_one_output_kernel[(N - K + 1,)](inp, kernel, out, N, K)
