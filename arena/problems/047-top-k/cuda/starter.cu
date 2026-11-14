#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// input: N floats. values: k floats (largest first). indices: k ints (position of each value in input).
// The outputs are uninitialized when solve is called.
void solve(const float* input, float* values, int* indices, int N, int k) {
    // TODO: launch your kernel(s)
}
