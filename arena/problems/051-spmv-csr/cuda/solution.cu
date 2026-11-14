#include <cuda_runtime.h>

// "CSR-vector": one WARP per row. The 32 lanes read consecutive nonzeros of the row (coalesced), multiply
// by the gathered x entries and combine the partial sums with shuffles. A long row is shared by 32 lanes
// instead of serializing in one thread.
__global__ void spmv_csr(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                         int M) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= M) return;                 // whole warps exit together, so the full-mask shuffles are safe
    int begin = row_ptr[warp], end = row_ptr[warp + 1];
    float sum = 0.f;
    for (int j = begin + lane; j < end; j += 32) sum += values[j] * __ldg(&x[col_idx[j]]);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) y[warp] = sum;
}

void solve(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y, int M, int N,
           int nnz) {
    int threads = 256;                      // 8 rows per block
    int blocks = (int)(((long long)M * 32 + threads - 1) / threads);
    spmv_csr<<<blocks, threads>>>(row_ptr, col_idx, values, x, y, M);
}
