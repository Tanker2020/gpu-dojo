#include <cuda_runtime.h>

#define THREADS 256

// Alternative: ONE pass over the row for the statistics, using Welford's update per thread and Chan's
// formula to merge (count, mean, M2) triples. Numerically as sound as the two-pass version (no
// E[x^2] - mean^2 cancellation) but the row is read twice instead of three times; the price is a
// division per element and a more intricate merge.
struct Welford { float n, mean, m2; };

__device__ __forceinline__ void w_add(Welford& w, float x) {
    w.n += 1.0f;
    float d = x - w.mean;
    w.mean += d / w.n;
    w.m2 += d * (x - w.mean);
}
__device__ __forceinline__ void w_merge(Welford& a, const Welford& b) {
    if (b.n == 0.0f) return;
    if (a.n == 0.0f) { a = b; return; }
    float n = a.n + b.n, d = b.mean - a.mean;
    a.mean += d * (b.n / n);
    a.m2 += b.m2 + d * d * (a.n * b.n / n);
    a.n = n;
}

__global__ void layer_norm_welford(const float* input, const float* gamma, const float* beta, float* output,
                                   int M, int N, float eps) {
    __shared__ Welford ws[THREADS / 32];
    __shared__ Welford total;
    const float* x = input + (size_t)blockIdx.x * N;
    float* y = output + (size_t)blockIdx.x * N;
    Welford w = {0.0f, 0.0f, 0.0f};
    for (int j = threadIdx.x; j < N; j += THREADS) w_add(w, x[j]);
    for (int o = 16; o > 0; o >>= 1) {
        Welford b;
        b.n = __shfl_down_sync(0xffffffffu, w.n, o);
        b.mean = __shfl_down_sync(0xffffffffu, w.mean, o);
        b.m2 = __shfl_down_sync(0xffffffffu, w.m2, o);
        w_merge(w, b);
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) ws[warp] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        Welford t = ws[0];
        for (int k = 1; k < THREADS / 32; ++k) w_merge(t, ws[k]);
        total = t;
    }
    __syncthreads();
    float mean = total.mean;
    float inv = rsqrtf(total.m2 / total.n + eps);
    for (int j = threadIdx.x; j < N; j += THREADS) y[j] = (x[j] - mean) * inv * gamma[j] + beta[j];
}

void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    layer_norm_welford<<<M, THREADS>>>(input, gamma, beta, output, M, N, eps);
}
