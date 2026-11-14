#include <cuda_runtime.h>

// One product per thread, a shared-memory tree per block, ONE atomicAdd per block. Short and needs no
// scratch buffer. Measured on this GPU it is as fast as the grid-stride version: the 156,250
// atomics onto one address are absorbed (the blocks overlap with the loads of other blocks).
__global__ void dot_kernel(const float* A, const float* B, float* output, int N) {
    __shared__ float s[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s[threadIdx.x] = i < N ? A[i] * B[i] : 0.0f;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(output, s[0]);
}

void solve(const float* A, const float* B, float* output, int N) {
    cudaMemset(output, 0, sizeof(float));
    dot_kernel<<<(N + 255) / 256, 256>>>(A, B, output, N);
}
