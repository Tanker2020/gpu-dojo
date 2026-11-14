#include <cuda_runtime.h>

// One thread per element; every matching thread does its own atomicAdd on the same address.
__global__ void count_kernel(const int* data, int* count, int K, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && data[i] == K) atomicAdd(count, 1);
}

void solve(const int* data, int* count, int K, int N) {
    cudaMemset(count, 0, sizeof(int));
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    count_kernel<<<blocks, threads>>>(data, count, K, N);
}
