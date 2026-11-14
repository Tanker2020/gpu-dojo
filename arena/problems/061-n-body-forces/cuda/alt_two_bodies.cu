#include <cuda_runtime.h>

// Two bodies per thread: tiled direct summation. A block of 128 threads owns 2 bodies per thread (256 bodies), loops over the body list in
// tiles of 256 that it loads cooperatively into shared memory (one float4 per thread: coalesced), and for every
// body j of the tile each thread accumulates the force on its two bodies: one shared-memory read feeds two
// interactions. The inner loop is unrolled; the inverse cube of the distance is rsqrtf-based (r2 * rsqrt(r2)^3
// = rsqrt(r2)^3). Bodies past N are padded with mass 0 and a far position so they contribute exactly 0.
#define BLOCK 128
#define TILE (2 * BLOCK)

__global__ void __launch_bounds__(BLOCK) nbody_tiled(const float4* __restrict__ pos, float* __restrict__ acc, int N, float eps2) {
    __shared__ float4 tile[TILE];
    int i0 = blockIdx.x * TILE + threadIdx.x, i1 = i0 + BLOCK;
    float4 p0 = i0 < N ? pos[i0] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 p1 = i1 < N ? pos[i1] : make_float4(0.f, 0.f, 0.f, 0.f);
    float a0x = 0.f, a0y = 0.f, a0z = 0.f, a1x = 0.f, a1y = 0.f, a1z = 0.f;
    for (int base = 0; base < N; base += TILE) {
        for (int k = threadIdx.x; k < TILE; k += BLOCK) {
            int j = base + k;
            tile[k] = j < N ? pos[j] : make_float4(0.f, 0.f, 0.f, 0.f);      // mass 0: contributes exactly 0
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < TILE; ++k) {
            float4 q = tile[k];
            float dx = q.x - p0.x, dy = q.y - p0.y, dz = q.z - p0.z;
            float r2 = dx * dx + dy * dy + dz * dz + eps2;
            float ri = rsqrtf(r2);
            float s = q.w * ri * ri * ri;
            a0x = fmaf(dx, s, a0x); a0y = fmaf(dy, s, a0y); a0z = fmaf(dz, s, a0z);
            dx = q.x - p1.x; dy = q.y - p1.y; dz = q.z - p1.z;
            r2 = dx * dx + dy * dy + dz * dz + eps2;
            ri = rsqrtf(r2);
            s = q.w * ri * ri * ri;
            a1x = fmaf(dx, s, a1x); a1y = fmaf(dy, s, a1y); a1z = fmaf(dz, s, a1z);
        }
        __syncthreads();
    }
    if (i0 < N) { acc[3 * i0] = a0x; acc[3 * i0 + 1] = a0y; acc[3 * i0 + 2] = a0z; }
    if (i1 < N) { acc[3 * i1] = a1x; acc[3 * i1 + 1] = a1y; acc[3 * i1 + 2] = a1z; }
}

void solve(const float* pos, float* acc, int N, float eps) {
    nbody_tiled<<<(N + TILE - 1) / TILE, BLOCK>>>(reinterpret_cast<const float4*>(pos), acc, N, eps * eps);
}
