#include <cuda_runtime.h>
#include <cstddef>

// One launch per matrix: 10,000 launches, each doing a few hundred multiply-adds.
__global__ void gemm_small(const float* A, const float* B, float* C, int M, int K, int N) {
    int r = threadIdx.y, c = threadIdx.x;
    if (r < M && c < N) {
        float s = 0;
        for (int k = 0; k < K; ++k) s += A[r * K + k] * B[k * N + c];
        C[r * N + c] = s;
    }
}

void solve(const float* h_A, const float* h_B, float* h_C, const int* h_dims, int count) {
    size_t na = 0, nb = 0, nc = 0;
    for (int i = 0; i < count; ++i) {
        int M = h_dims[3 * i], K = h_dims[3 * i + 1], N = h_dims[3 * i + 2];
        na += (size_t)M * K; nb += (size_t)K * N; nc += (size_t)M * N;
    }
    float *dA, *dB, *dC;
    cudaMalloc(&dA, na * 4); cudaMalloc(&dB, nb * 4); cudaMalloc(&dC, nc * 4);
    cudaMemcpy(dA, h_A, na * 4, cudaMemcpyHostToDevice);        // bulk copies: three in total
    cudaMemcpy(dB, h_B, nb * 4, cudaMemcpyHostToDevice);
    size_t oa = 0, ob = 0, oc = 0;
    for (int i = 0; i < count; ++i) {                            // ... but one launch per matrix
        int M = h_dims[3 * i], K = h_dims[3 * i + 1], N = h_dims[3 * i + 2];
        gemm_small<<<1, dim3(32, 32)>>>(dA + oa, dB + ob, dC + oc, M, K, N);
        oa += (size_t)M * K; ob += (size_t)K * N; oc += (size_t)M * N;
    }
    cudaMemcpy(h_C, dC, nc * 4, cudaMemcpyDeviceToHost);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
