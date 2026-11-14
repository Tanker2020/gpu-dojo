#include <cuda_runtime.h>

#define THREADS 256
#define PER 4
#define TILE (THREADS * PER)            // 1024 outputs per block
#define MAXW 4096
#define LMAX (TILE + MAXW - 1)

// A block produces TILE consecutive outputs. It stages the TILE + W - 1 inputs it needs in shared memory, then builds the
// window maxima by DOUBLING: after the step with distance m, a[i] = max(x[t0+i .. t0+i+2m-1]) is formed from two
// neighbouring partial maxima a[i] and a[i+m] of width m. Only log2(W) steps are needed instead of W - 1, and the final answer
// combines two overlapping power-of-two windows (they overlap, which is harmless for max):
//     out = max(a[i], a[i + W - m])   with m the largest power of two <= W.
// Two shared buffers are used alternately so no thread overwrites a value another thread still has to read.
__global__ void window_max(const float* __restrict__ x, float* __restrict__ out, int N, int W) {
    __shared__ float buf0[LMAX], buf1[LMAX];
    const int t0 = blockIdx.x * TILE;
    const int L = TILE + W - 1;
    float* src = buf0;
    float* dst = buf1;
    for (int i = threadIdx.x; i < L; i += THREADS) {
        int g = t0 + i;
        src[i] = g < N ? x[g] : -INFINITY;
    }
    __syncthreads();
    int m = 1;
    while (2 * m <= W) {
        for (int i = threadIdx.x; i < L; i += THREADS) dst[i] = i + m < L ? fmaxf(src[i], src[i + m]) : src[i];
        __syncthreads();
        float* tmp = src; src = dst; dst = tmp;
        m *= 2;
    }
    const int outN = N - W + 1;
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        int o = threadIdx.x + p * THREADS;
        if (t0 + o < outN) out[t0 + o] = fmaxf(src[o], src[o + W - m]);
    }
}

void solve(const float* x, float* out, int N, int W) {
    int outN = N - W + 1;
    window_max<<<(outN + TILE - 1) / TILE, THREADS>>>(x, out, N, W);
}
