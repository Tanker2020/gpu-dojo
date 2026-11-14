#include <cuda_runtime.h>

#define THREADS 256
#define BLOCKS 396

// Fused like the solution, but the block partials are combined with ONE float atomicAdd per block (396 atomics
// in total). The sum is scaled by 1/N before the atomic. Simpler than the ticket scheme; the result is not
// bit-for-bit reproducible because the atomics land in a different order from run to run.
__device__ __forceinline__ float sq(float a, float b) { float d = a - b; return d * d; }

__global__ void mse_atomic(const float* pred, const float* target, float* out, int N) {
    __shared__ float s_warp[THREADS / 32];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int stride = gridDim.x * THREADS;
    int n4 = N >> 2;
    float acc = 0.0f;
    const float4* p4 = reinterpret_cast<const float4*>(pred);
    const float4* t4 = reinterpret_cast<const float4*>(target);
    for (int i = blockIdx.x * THREADS + t; i < n4; i += stride) {
        float4 a = p4[i], b = t4[i];
        acc += sq(a.x, b.x) + sq(a.y, b.y) + sq(a.z, b.z) + sq(a.w, b.w);
    }
    for (int i = (n4 << 2) + blockIdx.x * THREADS + t; i < N; i += stride) acc += sq(pred[i], target[i]);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float w = lane < THREADS / 32 ? s_warp[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) w += __shfl_down_sync(0xffffffffu, w, o);
        if (lane == 0) atomicAdd(out, w / (float)N);
    }
}

void solve(const float* pred, const float* target, float* out, int N) {
    int blocks = (N / 4 + THREADS - 1) / THREADS;
    if (blocks < 1) blocks = 1;
    if (blocks > BLOCKS) blocks = BLOCKS;
    cudaMemset(out, 0, sizeof(float));
    mse_atomic<<<blocks, THREADS>>>(pred, target, out, N);
}
