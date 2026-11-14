"""Row-wise KL divergence: out[i] = sum_j P[i,j] * log(P[i,j] / Q[i,j]).

P and Q are float32 CUDA tensors of shape (N, C), row-major; out has N floats.
P==0 must contribute exactly 0 (the guard also avoids 0*log(0/0)=NaN).
N*C <= 40,000,000; C can be 1 or 200,000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def kl_kernel(p_ptr, q_ptr, out_ptr, n, c, BLOCK: tl.constexpr):
    # TODO: one program owns one row. Sum P*log(P/Q) over masked chunks, with
    # the P==0 term forced to 0, then store one value per row.
    pass


def solve(P, Q, out, N, C):
    BLOCK = 1024
    kl_kernel[(N,)](P, Q, out, N, C, BLOCK=BLOCK)
