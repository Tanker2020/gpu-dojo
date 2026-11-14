#include <cuda_runtime.h>
#include <cstddef>
#include <vector>

struct Job { int M, K, N, offA, offB, offC; };     // everything one block needs to find its matrices

// One block per matrix, 32 x 32 threads: thread (r, c) computes C[r][c]. A and B are staged in shared memory
// (at most 32 x 32 floats each) so the K-loop reads shared memory instead of global memory.
__global__ void batched_small_gemm(const float* A, const float* B, float* C, const Job* jobs) {
    __shared__ float sA[32 * 32], sB[32 * 32];
    Job j = jobs[blockIdx.x];
    int t = threadIdx.y * 32 + threadIdx.x;
    for (int i = t; i < j.M * j.K; i += 1024) sA[i] = A[j.offA + i];
    for (int i = t; i < j.K * j.N; i += 1024) sB[i] = B[j.offB + i];
    __syncthreads();
    int r = threadIdx.y, c = threadIdx.x;
    if (r < j.M && c < j.N) {
        float s = 0;
        for (int k = 0; k < j.K; ++k) s += sA[r * j.K + k] * sB[k * j.N + c];
        C[j.offC + r * j.N + c] = s;
    }
}

void solve(const float* h_A, const float* h_B, float* h_C, const int* h_dims, int count) {
    std::vector<Job> jobs(count);
    size_t na = 0, nb = 0, nc = 0;
    for (int i = 0; i < count; ++i) {
        int M = h_dims[3 * i], K = h_dims[3 * i + 1], N = h_dims[3 * i + 2];
        jobs[i] = {M, K, N, (int)na, (int)nb, (int)nc};
        na += (size_t)M * K; nb += (size_t)K * N; nc += (size_t)M * N;
    }
    float *dA, *dB, *dC;
    Job* dJ;
    cudaMalloc(&dA, na * 4); cudaMalloc(&dB, nb * 4); cudaMalloc(&dC, nc * 4); cudaMalloc(&dJ, count * sizeof(Job));
    cudaMemcpy(dA, h_A, na * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, h_B, nb * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dJ, jobs.data(), count * sizeof(Job), cudaMemcpyHostToDevice);   // the job table: 24 bytes per matrix
    batched_small_gemm<<<count, dim3(32, 32)>>>(dA, dB, dC, dJ);                  // ONE launch for all matrices
    cudaMemcpy(h_C, dC, nc * 4, cudaMemcpyDeviceToHost);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dJ);
}
