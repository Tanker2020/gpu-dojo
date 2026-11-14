#include <cuda_runtime.h>

__global__ void one_hot_kernel(const int* labels, float* out, int N, int C) {
    // TODO: write out[i * C + j] for the (i, j) this thread owns
}

// labels has N ints, out has N * C floats (row-major); both are device pointers.
void solve(const int* labels, float* out, int N, int C) {
    dim3 threads(32, 8);
    dim3 blocks((C + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);
    one_hot_kernel<<<blocks, threads>>>(labels, out, N, C);
}
