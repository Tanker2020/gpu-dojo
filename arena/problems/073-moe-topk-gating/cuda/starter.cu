#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// logits: T x E floats (row-major). For every token t:
//   p = softmax(logits[t]); take the k experts with the largest p (= the largest logits; ties -> the LOWER index first),
//   in descending order, and renormalize their probabilities to sum to 1.
//   indices[t * k + i] = the i-th chosen expert;  weights[t * k + i] = p[chosen] / sum of the k chosen p
void solve(const float* logits, int* indices, float* weights, int T, int E, int k) {
    // TODO: launch your kernel(s)
}
