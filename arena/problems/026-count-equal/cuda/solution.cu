#include <cuda_runtime.h>

// Grid-stride loop: each thread counts matches in a register, then one warp ballot/popc and one
// atomic per warp merge the partial counts.
__global__ void count_kernel(const int* data, int* count, int K, int N) {
    int local = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
        local += (data[i] == K);
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    if ((threadIdx.x & 31) == 0 && local) atomicAdd(count, local);
}

void solve(const int* data, int* count, int K, int N) {
    cudaMemset(count, 0, sizeof(int));
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 66 * 16) blocks = 66 * 16;
    count_kernel<<<blocks, threads>>>(data, count, K, N);
}
