#include <cuda_runtime.h>
#include <climits>

// One 256-thread BLOCK per row: the better choice when there are few, very long rows (for instance
// M = 1 and N = 10 million), because one warp per row would leave most of the GPU idle. For the
// benchmark shape (16384 rows of 4096) it is also fast: 16 elements per thread.
__global__ void row_argmax_block(const float* input, int* output, int M, int N) {
    int row = blockIdx.x;
    const float* p = input + (size_t)row * N;
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = p[j];
        if (v > bv) { bv = v; bi = j; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float wv[8];
    __shared__ int wi[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? wv[lane] : -INFINITY;
        bi = lane < 8 ? wi[lane] : INT_MAX;
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) output[row] = bi;
    }
}

void solve(const float* input, int* output, int M, int N) {
    row_argmax_block<<<M, 256>>>(input, output, M, N);
}
