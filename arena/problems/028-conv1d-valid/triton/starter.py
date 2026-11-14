"""1D valid convolution: out[i] = sum_j input[i+j] * kernel[j].

input has N floats, kernel has K floats, out has N-K+1 floats. K can be 1 or
2047; N can be 16,000,000 in tests. The halo must be masked. Use 64-bit
offsets. Checked with atol 1e-3 and rtol 1e-4.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def conv1d_kernel(input_ptr, kernel_ptr, out_ptr, n, k, BO: tl.constexpr, BK: tl.constexpr):
    # TODO: one program owns BO consecutive outputs. Accumulate a (BO, BK)
    # masked tile of input times the matching filter taps, chunking over K.
    pass


def solve(inp, kernel, out, N, K):
    BO, BK = 64, 32
    conv1d_kernel[(triton.cdiv(N - K + 1, BO),)](inp, kernel, out, N, K, BO=BO, BK=BK)
