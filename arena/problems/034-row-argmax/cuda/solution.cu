#include <cuda_runtime.h>
#include <climits>

// One warp per row. Lane l scans columns l, l+32, l+64, ... of the row (consecutive lanes read
// consecutive addresses: coalesced), keeps its best (value, index), and the 32 pairs are combined with
// shuffles. Equal values: the smaller index wins, so the tree order does not matter.
__global__ void row_argmax_kernel(const float* input, int* output, int M, int N) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= M) return;                        // whole warps exit together
    const float* p = input + (size_t)row * N;
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int j = lane; j < N; j += 32) {
        float v = p[j];
        if (v > bv) { bv = v; bi = j; }          // j only grows, so strict > keeps this lane's first tie
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) output[row] = bi;
}

void solve(const float* input, int* output, int M, int N) {
    int threads = 256;                           // 8 warps = 8 rows per block
    int blocks = (M + 7) / 8;
    row_argmax_kernel<<<blocks, threads>>>(input, output, M, N);
}
