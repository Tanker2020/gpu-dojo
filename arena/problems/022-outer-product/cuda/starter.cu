#include <cuda_runtime.h>

__global__ void outer_kernel(const float* u, const float* v, float* out, int M, int N) {
    // TODO: out[i * N + j] = u[i] * v[j]
}

// u (M floats), v (N floats), out (M * N floats, row-major) are device pointers.
void solve(const float* u, const float* v, float* out, int M, int N) {
    dim3 threads(32, 8);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    outer_kernel<<<blocks, threads>>>(u, v, out, M, N);
}
