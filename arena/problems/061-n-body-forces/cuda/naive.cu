#include <cuda_runtime.h>

// Naive: one thread per body, a loop over all N bodies read straight from global memory. Every thread reads the
// same body at the same time (a broadcast through the L1 cache), so it works, but it issues one 16-byte global
// load for ~20 flops, and the interaction uses sqrtf and a division.
__global__ void nbody_global(const float4* __restrict__ pos, float* __restrict__ acc, int N, float eps2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float4 pi = pos[i];
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int j = 0; j < N; ++j) {
        float4 pj = pos[j];
        float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
        float r2 = dx * dx + dy * dy + dz * dz + eps2;
        float inv = 1.0f / (r2 * sqrtf(r2));
        float s = pj.w * inv;
        ax += dx * s; ay += dy * s; az += dz * s;
    }
    acc[3 * i] = ax; acc[3 * i + 1] = ay; acc[3 * i + 2] = az;
}

void solve(const float* pos, float* acc, int N, float eps) {
    nbody_global<<<(N + 127) / 128, 128>>>(reinterpret_cast<const float4*>(pos), acc, N, eps * eps);
}
