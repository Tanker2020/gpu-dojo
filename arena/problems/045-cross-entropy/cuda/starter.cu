#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// logits: N x C row-major floats, labels: N ints in [0, C), out: ONE float (uninitialized). All device pointers.
// out[0] = mean over rows of ( log(sum_j exp(logits[i][j])) - logits[i][labels[i]] ), computed stably.
void solve(const float* logits, const int* labels, float* out, int N, int C) {
    // TODO: launch your kernel(s)
}
