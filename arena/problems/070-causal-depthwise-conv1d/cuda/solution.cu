#include <cuda_runtime.h>

#define THREADS 256
#define PER 4                         // outputs per thread
#define TILE (THREADS * PER)          // 1024 outputs per block
#define MAXK 16

// Grid: (tiles along L, channels, batch). A block stages x[t0 - (K-1) .. t0 + TILE - 1] of ONE (b, c) row in shared memory
// (zeros before the start of the row) together with that channel's K weights; every thread then produces PER outputs t,
// t + THREADS, t + 2*THREADS, ... from shared memory (consecutive threads read consecutive addresses: no bank conflicts,
// coalesced stores). x is read from global memory exactly once (plus a K-1 halo per tile).
__global__ void causal_conv(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                            float* __restrict__ y, int C, int L, int K) {
    __shared__ float s[TILE + MAXK - 1];
    __shared__ float sw[MAXK];
    const int c = blockIdx.y;
    const size_t row = (size_t)blockIdx.z * C + c;
    const float* xr = x + row * L;
    float* yr = y + row * L;
    const int t0 = blockIdx.x * TILE;
    for (int i = threadIdx.x; i < TILE + K - 1; i += THREADS) {
        int src = t0 - (K - 1) + i;
        s[i] = (src >= 0 && src < L) ? xr[src] : 0.0f;
    }
    if (threadIdx.x < K) sw[threadIdx.x] = w[(size_t)c * K + threadIdx.x];
    __syncthreads();
    const float b = bias[c];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        int o = threadIdx.x + p * THREADS;          // output offset inside the tile
        if (t0 + o < L) {
            float acc = b;
            for (int j = 0; j < K; ++j) acc += sw[j] * s[o + j];
            yr[t0 + o] = acc;
        }
    }
}

void solve(const float* x, const float* w, const float* bias, float* y, int batch, int C, int L, int K) {
    dim3 grid((L + TILE - 1) / TILE, C, batch);
    causal_conv<<<grid, THREADS>>>(x, w, bias, y, C, L, K);
}
