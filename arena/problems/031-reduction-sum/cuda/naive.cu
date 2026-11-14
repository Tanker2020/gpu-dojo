#include <cuda_runtime.h>

// Naive: a single block of 1024 threads sums the whole array. It is correct and simple, but one block
// runs on one SM (1 of 66), so only a small fraction of the memory bandwidth can be used.
__global__ void sum_one_block(const float* input, float* output, int N) {
    __shared__ float s[1024];
    float sum = 0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sum += input[i];
    s[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[0] = s[0];
}

void solve(const float* input, float* output, int N) {
    sum_one_block<<<1, 1024>>>(input, output, N);
}
