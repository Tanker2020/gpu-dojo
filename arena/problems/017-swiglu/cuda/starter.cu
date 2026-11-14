#include <cuda_runtime.h>
#include <math.h>

__global__ void swiglu_kernel(const float* input, float* out, int N) {
    // TODO: out[i] = silu(input[i]) * input[i + N]
}

// input (2N floats: gate half, then value half) and out (N floats) are device pointers.
void solve(const float* input, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    swiglu_kernel<<<blocks, threads>>>(input, out, N);
}
