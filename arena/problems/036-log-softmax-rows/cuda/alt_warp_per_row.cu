#include <cuda_runtime.h>

// Alternative: one warp per row (8 rows per 256-thread block). Pass 1: each lane scans columns lane, lane+32, ... keeping a running pair (m, s)
// with s = sum of exp(x - m) (online log-sum-exp: ONE pass gives both the max and the sum); the 32 pairs
// are merged with shuffles. Pass 2: re-read the row (it is still in the cache) and write x - lse.
__global__ void log_softmax_kernel(const float* input, float* output, int M, int N) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= M) return;                        // whole warps exit together
    const float* x = input + (size_t)row * N;
    float m = -INFINITY, s = 0.0f;
    for (int j = lane; j < N; j += 32) {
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
    m = __shfl_sync(0xffffffffu, m, 0);          // broadcast lane 0's result
    s = __shfl_sync(0xffffffffu, s, 0);
    float lse = m + logf(s);
    float* y = output + (size_t)row * N;
    for (int j = lane; j < N; j += 32) y[j] = x[j] - lse;
}

void solve(const float* input, float* output, int M, int N) {
    int threads = 256;                           // 8 warps = 8 rows per block
    int blocks = (M + 7) / 8;
    log_softmax_kernel<<<blocks, threads>>>(input, output, M, N);
}
