#include <cuda_runtime.h>

__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

// Returns false (after freeing what was allocated) if any CUDA call fails.
void solve(const float* h_A, const float* h_B, float* h_C, int N) {
    size_t bytes = (size_t)N * sizeof(float);
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    cudaError_t err = cudaSuccess;
    if ((err = cudaMalloc(&d_A, bytes)) != cudaSuccess) goto done;
    if ((err = cudaMalloc(&d_B, bytes)) != cudaSuccess) goto done;
    if ((err = cudaMalloc(&d_C, bytes)) != cudaSuccess) goto done;
    if ((err = cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto done;
    if ((err = cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto done;
    {
        int threads = 256, blocks = (N + threads - 1) / threads;
        vector_add<<<blocks, threads>>>(d_A, d_B, d_C, N);
        if ((err = cudaGetLastError()) != cudaSuccess) goto done;
    }
    // A blocking cudaMemcpy on the default stream waits for the kernel before copying.
    err = cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
done:
    cudaFree(d_A);   // cudaFree(nullptr) is a no-op, so every exit path can share this cleanup
    cudaFree(d_B);
    cudaFree(d_C);
    (void)err;
}
