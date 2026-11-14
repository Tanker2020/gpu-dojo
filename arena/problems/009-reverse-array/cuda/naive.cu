#include <cuda_runtime.h>

// Out-of-place: write the reversed array to a scratch buffer, then copy it back.
__global__ void reverse_copy(const float* data, float* tmp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) tmp[N - 1 - i] = data[i];
}

void solve(float* data, int N) {
    float* tmp = nullptr;
    cudaMalloc(&tmp, (size_t)N * sizeof(float));
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    reverse_copy<<<blocks, threads>>>(data, tmp, N);
    cudaMemcpy(data, tmp, (size_t)N * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaFree(tmp);
}
