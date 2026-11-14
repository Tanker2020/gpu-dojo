#include <cuda_runtime.h>

// Naive: one block per query adds up its range directly (threads stride over the range, then a block reduction).
// Every query reads its whole range from memory, so the cost is the SUM OF THE RANGE LENGTHS: for long queries
// that is gigabytes of traffic.
__global__ void range_sum_direct(const float* A, const int* L, const int* R, float* out) {
    __shared__ float s_warp[32];
    int q = blockIdx.x;
    int l = L[q], r = R[q];
    float s = 0.0f;
    for (int i = l + threadIdx.x; i <= r; i += blockDim.x) s += A[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) s_warp[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float w = threadIdx.x < blockDim.x / 32 ? s_warp[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) w += __shfl_down_sync(0xffffffffu, w, o);
        if (threadIdx.x == 0) out[q] = w;
    }
}

void solve(const float* A, const int* L, const int* R, float* out, int N, int Q) {
    range_sum_direct<<<Q, 256>>>(A, L, R, out);
}
