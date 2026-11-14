#include <cuda_runtime.h>

// Shared-memory tiling, ONE body per thread: each block loads 256 bodies at a time (one float4 per thread, coalesced) into shared memory and
// every thread accumulates its own body against the tile with rsqrtf; the inner loop is unrolled and the reads of the tile are
// broadcasts (all threads read the same entry), so they are conflict-free. Bodies past N have mass 0 and contribute exactly 0.
#define BLOCK 256

__global__ void nbody_tiled1(const float4* __restrict__ pos, float* __restrict__ acc, int N, float eps2) {
    __shared__ float4 tile[BLOCK];
    int i = blockIdx.x * BLOCK + threadIdx.x;
    float4 pi = i < N ? pos[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int base = 0; base < N; base += BLOCK) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = j < N ? pos[j] : make_float4(0.f, 0.f, 0.f, 0.f);     // mass 0: contributes exactly 0
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < BLOCK; ++k) {
            float4 q = tile[k];
            float dx = q.x - pi.x, dy = q.y - pi.y, dz = q.z - pi.z;
            float r2 = dx * dx + dy * dy + dz * dz + eps2;
            float ri = rsqrtf(r2);
            float s = q.w * ri * ri * ri;
            ax = fmaf(dx, s, ax); ay = fmaf(dy, s, ay); az = fmaf(dz, s, az);
        }
        __syncthreads();
    }
    if (i < N) { acc[3 * i] = ax; acc[3 * i + 1] = ay; acc[3 * i + 2] = az; }
}

void solve(const float* pos, float* acc, int N, float eps) {
    nbody_tiled1<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(reinterpret_cast<const float4*>(pos), acc, N, eps * eps);
}
