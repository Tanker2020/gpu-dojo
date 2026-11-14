#include <cuda_runtime.h>
#include <math.h>

__global__ void distance_kernel(const float* p, const float* q, float* out, int N) {
    // TODO: out[i] = distance between point i of p and point i of q
}

// p and q hold N interleaved (x, y, z) points (3N floats each); out has N floats.
void solve(const float* p, const float* q, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    distance_kernel<<<blocks, threads>>>(p, q, out, N);
}
