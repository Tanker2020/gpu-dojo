#include <cuda_runtime.h>

// Naive: ONE block of 1024 threads does everything: pass 1 finds the maximum, pass 2 the sum of
// exp(x - max), pass 3 writes the outputs. Numerically correct, but a block runs on one of the 66 SMs
// and the input is streamed three times through it.
__global__ void softmax_one_block(const float* input, float* output, int N) {
    __shared__ float red[1024];
    float m = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) m = fmaxf(m, input[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    float mx = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sum += expf(input[i] - mx);
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = 1.0f / red[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) output[i] = expf(input[i] - mx) * inv;
}

void solve(const float* input, float* output, int N) {
    softmax_one_block<<<1, 1024>>>(input, output, N);
}
