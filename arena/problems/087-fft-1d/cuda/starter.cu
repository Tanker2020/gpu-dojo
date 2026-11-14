#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// input / output: N complex numbers stored interleaved, (re, im) float pairs, so 2N floats each. N is a power of two.
// Compute the forward DFT:  output[k] = sum_n input[n] * exp(-2*pi*i*n*k / N)   (no 1/N scaling).
void solve(const float* input, float* output, int N) {
    // TODO: launch your kernel(s)
}
