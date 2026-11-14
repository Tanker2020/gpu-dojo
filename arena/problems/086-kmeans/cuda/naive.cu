#include <cuda_runtime.h>

// The first version everyone writes: one thread per point reads the centroids straight from global memory, and every point adds
// its coordinates to the global sums with a 64-bit atomic. Two kernels per iteration (assign + accumulate, then update).
__global__ void assign_accumulate(const int* pts, const int* cen, int* labels, long long* gsum, int* gcnt, int N, int K, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int best = 0;
    long long bd = -1;
    for (int k = 0; k < K; ++k) {
        long long dd = 0;
        for (int j = 0; j < D; ++j) { long long df = (long long)pts[(size_t)i * D + j] - cen[k * D + j]; dd += df * df; }
        if (bd < 0 || dd < bd) { bd = dd; best = k; }
    }
    labels[i] = best;
    atomicAdd(&gcnt[best], 1);
    for (int j = 0; j < D; ++j) atomicAdd((unsigned long long*)&gsum[best * D + j], (unsigned long long)(long long)pts[(size_t)i * D + j]);
}
__global__ void update(long long* gsum, int* gcnt, int* cen, int K, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K * D) return;
    int k = i / D;
    if (gcnt[k] > 0) cen[i] = (int)(gsum[i] / gcnt[k]);
}

void solve(const int* points, const int* centroids_init, int* labels, int* centroids, int N, int K, int D, int iters) {
    long long* gsum; int* gcnt;
    cudaMalloc(&gsum, (size_t)K * D * 8);
    cudaMalloc(&gcnt, (size_t)K * 4);
    cudaMemcpy(centroids, centroids_init, (size_t)K * D * 4, cudaMemcpyDeviceToDevice);
    for (int it = 0; it < iters; ++it) {
        cudaMemset(gsum, 0, (size_t)K * D * 8);
        cudaMemset(gcnt, 0, (size_t)K * 4);
        assign_accumulate<<<(N + 255) / 256, 256>>>(points, centroids, labels, gsum, gcnt, N, K, D);
        update<<<(K * D + 127) / 128, 128>>>(gsum, gcnt, centroids, K, D);
    }
    cudaFree(gsum); cudaFree(gcnt);
}
