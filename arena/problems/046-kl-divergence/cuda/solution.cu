#include <cuda_runtime.h>
#include <math.h>

#define THREADS 256

// One term of the divergence. P == 0 contributes exactly 0 (the guard also keeps 0 * log(0 / 0) from becoming NaN).
__device__ __forceinline__ float term(float p, float q) { return p > 0.0f ? p * __logf(p / q) : 0.0f; }

// Long rows (C >= 1024): a whole block per row, float4 loads of P and Q when the row is 16-byte aligned,
// private sums, shuffles, one shared-memory step.
__global__ void kl_block_row(const float* P, const float* Q, float* out, int C) {
    __shared__ float s_w[THREADS / 32];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* p = P + (size_t)blockIdx.x * C;
    const float* q = Q + (size_t)blockIdx.x * C;
    float acc = 0.0f;
    if ((C & 3) == 0) {
        const float4* p4 = reinterpret_cast<const float4*>(p);
        const float4* q4 = reinterpret_cast<const float4*>(q);
        for (int i = t; i < (C >> 2); i += THREADS) {
            float4 a = p4[i], b = q4[i];
            acc += term(a.x, b.x) + term(a.y, b.y) + term(a.z, b.z) + term(a.w, b.w);
        }
    } else {
        for (int i = t; i < C; i += THREADS) acc += term(p[i], q[i]);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float w = lane < THREADS / 32 ? s_w[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) w += __shfl_down_sync(0xffffffffu, w, o);
        if (lane == 0) out[blockIdx.x] = w;
    }
}

// Short rows: a warp per row (8 rows per block), consecutive lanes read consecutive elements.
__global__ void kl_warp_row(const float* P, const float* Q, float* out, int N, int C) {
    int row = blockIdx.x * (THREADS / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;                              // whole warp leaves together: no later __syncthreads
    const float* p = P + (size_t)row * C;
    const float* q = Q + (size_t)row * C;
    float acc = 0.0f;
    for (int i = lane; i < C; i += 32) acc += term(p[i], q[i]);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) out[row] = acc;
}

void solve(const float* P, const float* Q, float* out, int N, int C) {
    if (C >= 1024) kl_block_row<<<N, THREADS>>>(P, Q, out, C);
    else           kl_warp_row<<<(N + 7) / 8, THREADS>>>(P, Q, out, N, C);
}
