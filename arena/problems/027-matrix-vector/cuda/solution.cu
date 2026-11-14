#include <cuda_runtime.h>

// One warp per row. Lane l reads elements l, l+32, l+64, ... of the row (coalesced), keeps a private
// partial sum, and the 32 partials are combined with warp shuffles.
__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int N) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= M) return;                       // whole warps exit together
    const float* row = A + (size_t)warp * N;
    float s = 0.0f;
    for (int j = lane; j < N; j += 32) s += row[j] * x[j];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
    if (lane == 0) y[warp] = s;
}

void solve(const float* A, const float* x, float* y, int M, int N) {
    int threads = 256;                           // 8 warps = 8 rows per block
    int blocks = (M + 7) / 8;
    gemv_kernel<<<blocks, threads>>>(A, x, y, M, N);
}
