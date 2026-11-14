#include <cuda_runtime.h>

// Naive: one thread per update, one global atomicAdd each. Updates to different addresses run in parallel in the
// L2 cache; updates to the same address are serialized there.
__global__ void scatter_atomic(const int* idx, const float* val, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(&out[idx[i]], val[i]);
}

void solve(const int* idx, const float* val, float* out, int N, int M) {
    scatter_atomic<<<(N + 255) / 256, 256>>>(idx, val, out, N);
}
