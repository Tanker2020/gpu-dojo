#include <cuda_runtime.h>

#define THREADS 256

// (Variant: always ONE row per block, so small rows leave most threads idle.) The whole transform of a row happens in shared memory: x is read once and y written once (8 bytes per element).
// A block handles R = max(1, 512 / n) rows (so small rows are packed and every block has >= 256 butterflies per stage).
// Stage h (h = 1, 2, 4, ..., n/2) pairs element i with i + h inside each aligned group of 2h elements:
//     (a, b) -> (a + b, a - b)
// Butterfly number b of a stage touches i = (b / h) * 2h + (b % h) and i + h; those pairs are disjoint, so the
// threads of a stage never touch the same element, and one __syncthreads() between stages is enough.
__global__ void fwht_rows(const float* __restrict__ x, float* __restrict__ y, int M, int n, int R) {
    extern __shared__ float s[];
    const int row0 = blockIdx.x * R;
    const int rows = min(R, M - row0);
    const int count = rows * n;                      // valid elements in this block
    const size_t base = (size_t)row0 * n;
    for (int e = threadIdx.x; e < R * n; e += THREADS) s[e] = e < count ? x[base + e] : 0.0f;
    __syncthreads();
    const int nb = R * n / 2;                        // butterflies per stage
    for (int lg = 0; (1 << lg) < n; ++lg) {
        const int h = 1 << lg;
        for (int b = threadIdx.x; b < nb; b += THREADS) {
            int i = ((b >> lg) << (lg + 1)) | (b & (h - 1));
            float a = s[i], c = s[i + h];
            s[i] = a + c;
            s[i + h] = a - c;
        }
        __syncthreads();
    }
    for (int e = threadIdx.x; e < count; e += THREADS) y[base + e] = s[e];
}

void solve(const float* x, float* y, int M, int n) {
    int R = 1;  // one row per block, whatever n is
    int blocks = (M + R - 1) / R;
    size_t smem = (size_t)R * n * sizeof(float);
    fwht_rows<<<blocks, THREADS, smem>>>(x, y, M, n, R);
}
