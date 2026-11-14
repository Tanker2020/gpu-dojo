#include <cuda_runtime.h>
#include <math.h>

// One thread per point. The three coordinates of a point are adjacent in memory; neighbouring threads
// read addresses 12 bytes apart, and the three loads of a warp together cover a contiguous 384-byte
// span that L1 serves without wasting DRAM traffic.
__global__ void distance_kernel(const float* p, const float* q, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float dx = p[3 * i] - q[3 * i];
        float dy = p[3 * i + 1] - q[3 * i + 1];
        float dz = p[3 * i + 2] - q[3 * i + 2];
        out[i] = sqrtf(dx * dx + dy * dy + dz * dz);
    }
}

void solve(const float* p, const float* q, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    distance_kernel<<<blocks, threads>>>(p, q, out, N);
}
