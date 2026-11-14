"""Linear layer with bias and ReLU: Y = ReLU(X @ W^T + bias).

X is float32 (batch, in_f), W is (out_f, in_f), bias is (out_f), Y is
(batch, out_f). batch,out_f <= 8192; in_f can be 1 or 1000.
Use tl.dot with input_precision="ieee"; pad K to the block size with masks.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def linear_relu_kernel(x_ptr, w_ptr, bias_ptr, y_ptr, batch, in_f, out_f,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # TODO: one program owns a BM x BN output tile. Accumulate X tile @ W^T
    # tile with tl.dot(..., input_precision="ieee"), then add bias and ReLU.
    pass


def solve(X, W, bias, Y, batch, in_f, out_f):
    BM, BN, BK = 64, 64, 32
    linear_relu_kernel[(triton.cdiv(batch, BM), triton.cdiv(out_f, BN))](
        X, W, bias, Y, batch, in_f, out_f, BM=BM, BN=BN, BK=BK)
