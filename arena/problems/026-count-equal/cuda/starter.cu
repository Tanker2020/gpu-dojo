#include <cuda_runtime.h>

__global__ void count_kernel(const int* data, int* count, int K, int N) {
    // TODO: add the number of elements equal to K to *count
}

// data (N ints) and count (one int) are device pointers; count is NOT zeroed for you.
void solve(const int* data, int* count, int K, int N) {
    cudaMemset(count, 0, sizeof(int));
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    count_kernel<<<blocks, threads>>>(data, count, K, N);
}
