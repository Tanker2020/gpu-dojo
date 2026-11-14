#include <cuda_runtime.h>

// One 256-thread BLOCK per row. Pass 1: every thread scans columns tid, tid+256, ... keeping a running
// pair (m, s) with s = sum of exp(x - m) (online log-sum-exp: ONE pass gives both the max and the sum);
// the pairs are merged with shuffles and a small shared array. Pass 2: re-read the row (it is still in
// the cache) and write x - lse. 256 threads per row means 8x more independent loads in flight per row
// than a warp, and it also works for a few very long rows (M = 1, N = 10 million).
__global__ void log_softmax_block(const float* input, float* output, int M, int N) {
    int row = blockIdx.x;
    const float* x = input + (size_t)row * N;
    float m = -INFINITY, s = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = x[j];
        if (v > m) { s = s * expf(m - v) + 1.0f; m = v; }
        else s += expf(v - m);
    }
    for (int o = 16; o > 0; o >>= 1) {
        float m2 = __shfl_down_sync(0xffffffffu, m, o), s2 = __shfl_down_sync(0xffffffffu, s, o);
        if (m2 != -INFINITY) {
            if (m == -INFINITY) { m = m2; s = s2; }
            else { float nm = fmaxf(m, m2); s = s * expf(m - nm) + s2 * expf(m2 - nm); m = nm; }
        }
    }
    __shared__ float wm[8], ws[8], lse_s;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { wm[warp] = m; ws[warp] = s; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mm = -INFINITY, ss = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (wm[w] == -INFINITY) continue;
            if (mm == -INFINITY) { mm = wm[w]; ss = ws[w]; }
            else { float nm = fmaxf(mm, wm[w]); ss = ss * expf(mm - nm) + ws[w] * expf(wm[w] - nm); mm = nm; }
        }
        lse_s = mm + logf(ss);
    }
    __syncthreads();
    float lse = lse_s;
    float* y = output + (size_t)row * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) y[j] = x[j] - lse;
}

void solve(const float* input, float* output, int M, int N) {
    log_softmax_block<<<M, 256>>>(input, output, M, N);
}
