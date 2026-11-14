#include <cuda_runtime.h>

// Like the naive kernel (one thread per body, bodies read from global memory) but with rsqrtf instead of sqrtf and a
// division. Shows how much of the naive cost is the arithmetic and how much is the memory path.
__global__ void nbody_global_rsqrt(const float4* __restrict__ pos, float* __restrict__ acc, int N, float eps2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float4 pi = pos[i];
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int j = 0; j < N; ++j) {
        float4 pj = pos[j];
        float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
        float r2 = dx * dx + dy * dy + dz * dz + eps2;
        float ri = rsqrtf(r2);
        float s = pj.w * ri * ri * ri;
        ax = fmaf(dx, s, ax); ay = fmaf(dy, s, ay); az = fmaf(dz, s, az);
    }
    acc[3 * i] = ax; acc[3 * i + 1] = ay; acc[3 * i + 2] = az;
}

void solve(const float* pos, float* acc, int N, float eps) {
    nbody_global_rsqrt<<<(N + 127) / 128, 128>>>(reinterpret_cast<const float4*>(pos), acc, N, eps * eps);
}
