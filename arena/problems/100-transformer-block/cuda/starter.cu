#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// One pre-norm transformer decoder block on a single sequence of S tokens with model width D, H heads (dh = D / H) and an MLP of width F.
// All arrays are row-major float. x, out: S x D. Weight matrices are stored (input, output): Wq, Wk, Wv, Wo: D x D, W1: D x F, W2: F x D.
//   h1  = LayerNorm(x) * ln1_g + ln1_b            (per row; mean, biased variance, rstd = 1 / sqrt(var + 1e-5))
//   q, k, v = h1 Wq, h1 Wk, h1 Wv                  head hd owns the columns hd*dh .. hd*dh + dh - 1
//   a   = causal multi-head attention: row i of head hd = sum over j <= i of softmax_j(q_i . k_j / sqrt(dh)) * v_j, heads concatenated
//   x2  = x + a Wo
//   h2  = LayerNorm(x2) * ln2_g + ln2_b           (same eps)
//   out = x2 + gelu(h2 W1) W2                      gelu(u) = 0.5 u (1 + tanh(sqrt(2/pi) (u + 0.044715 u^3)))
void solve(const float* x, const float* ln1_g, const float* ln1_b, const float* Wq, const float* Wk, const float* Wv, const float* Wo,
           const float* ln2_g, const float* ln2_b, const float* W1, const float* W2, float* out, int S, int D, int H, int F) {
    // TODO: launch your kernel(s)
}
