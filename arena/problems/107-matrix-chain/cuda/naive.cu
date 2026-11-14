#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>
#include <vector>

// C (M x N) = A (M x K) * B (K x N), row-major, 32 x 32 shared-memory tiles
__global__ void gemm32(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ float sa[32][32], sb[32][33];
    int r = blockIdx.y * 32 + threadIdx.y, c = blockIdx.x * 32 + threadIdx.x;
    float s = 0;
    for (int t = 0; t < K; t += 32) {
        sa[threadIdx.y][threadIdx.x] = (r < M && t + threadIdx.x < K) ? A[(size_t)r * K + t + threadIdx.x] : 0.f;
        sb[threadIdx.y][threadIdx.x] = (t + threadIdx.y < K && c < N) ? B[(size_t)(t + threadIdx.y) * N + c] : 0.f;
        __syncthreads();
        for (int q = 0; q < 32; ++q) s += sa[threadIdx.y][q] * sb[q][threadIdx.x];
        __syncthreads();
    }
    if (r < M && c < N) C[(size_t)r * N + c] = s;
}

// Design 1: multiply strictly left to right, ((A1 A2) A3) ... Memory is fine (three live matrices at most),
// but the order ignores the dimensions, so the work can be 50x what the best order needs.
void solve(const float* h_mats, const int* h_dims, int k, float* h_out) {
    size_t off = 0;
    int M = h_dims[0];
    if (k == 1) { memcpy(h_out, h_mats, (size_t)M * h_dims[1] * 4); return; }
    float* cur;
    cudaMalloc(&cur, (size_t)M * h_dims[1] * 4);
    cudaMemcpy(cur, h_mats, (size_t)M * h_dims[1] * 4, cudaMemcpyHostToDevice);
    off = (size_t)M * h_dims[1];
    for (int i = 1; i < k; ++i) {
        int K = h_dims[i], N = h_dims[i + 1];
        float *nxt, *res;
        cudaMalloc(&nxt, (size_t)K * N * 4);
        cudaMemcpy(nxt, h_mats + off, (size_t)K * N * 4, cudaMemcpyHostToDevice);
        off += (size_t)K * N;
        cudaMalloc(&res, (size_t)M * N * 4);
        gemm32<<<dim3((N + 31) / 32, (M + 31) / 32), dim3(32, 32)>>>(cur, nxt, res, M, K, N);
        cudaFree(cur); cudaFree(nxt);
        cur = res;
    }
    cudaMemcpy(h_out, cur, (size_t)M * h_dims[k] * 4, cudaMemcpyDeviceToHost);
    cudaFree(cur);
}
