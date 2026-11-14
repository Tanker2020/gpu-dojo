#include <cuda_runtime.h>

// Lloyd's k-means, integer arithmetic. Per iteration two kernels:
//   assign_accumulate: a persistent block loops over its chunk of points. The centroids sit in shared memory (padded to a multiple of 4
//     coordinates and read as int4, so a distance term costs a fraction of an instruction), each thread finds the nearest centroid of
//     one point (strict '<' keeps the smallest index on ties), writes the label and adds the point to PER-BLOCK sums in shared memory
//     (32-bit: a block's sum cannot overflow). At the end the block adds its K*D sums and K counts to the global 64-bit sums.
//   update: K*D threads divide sums by counts (64-bit integer division, truncating) and clear the accumulators for the next iteration.
#define THREADS 256
#define MAXKD 4096                               // K * padded D must fit this (K <= 128, D <= 32)

__global__ void __launch_bounds__(THREADS)
assign_accumulate(const int* __restrict__ pts, const int* __restrict__ cen, int* __restrict__ labels,
                  long long* __restrict__ gsum, int* __restrict__ gcnt, int N, int K, int D, int Dp, int chunk) {
    __shared__ __align__(16) int sc[MAXKD];      // centroids, [K][Dp]
    __shared__ int ssum[MAXKD];                  // this block's sums, [K][D]
    __shared__ int scnt[128];
    for (int i = threadIdx.x; i < K * Dp; i += THREADS) { int k = i / Dp, j = i % Dp; sc[i] = j < D ? cen[k * D + j] : 0; }
    for (int i = threadIdx.x; i < K * D; i += THREADS) ssum[i] = 0;
    if (threadIdx.x < K) scnt[threadIdx.x] = 0;
    __syncthreads();
    const int lo = blockIdx.x * chunk, hi = min(N, lo + chunk);
    for (int i = lo + threadIdx.x; i < hi; i += THREADS) {
        int p[32];
        const int* row = pts + (size_t)i * D;
        #pragma unroll
        for (int j = 0; j < 32; ++j) p[j] = (j < D) ? row[j] : 0;
        int best = 0, bd = 0x7fffffff;
        for (int k = 0; k < K; ++k) {
            const int4* c4 = reinterpret_cast<const int4*>(sc + k * Dp);
            int dd = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (4 * j < Dp) {
                    int4 c = c4[j];
                    int d0 = p[4 * j] - c.x, d1 = p[4 * j + 1] - c.y, d2 = p[4 * j + 2] - c.z, d3 = p[4 * j + 3] - c.w;
                    dd += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                }
            }
            if (dd < bd) { bd = dd; best = k; }
        }
        labels[i] = best;
        atomicAdd(&scnt[best], 1);
        for (int j = 0; j < D; ++j) atomicAdd(&ssum[best * D + j], p[j]);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < K * D; i += THREADS) atomicAdd((unsigned long long*)&gsum[i], (unsigned long long)(long long)ssum[i]);
    if (threadIdx.x < K) atomicAdd(&gcnt[threadIdx.x], scnt[threadIdx.x]);
}

__global__ void update(long long* gsum, int* gcnt, int* cen, int K, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K * D) return;
    int k = i / D;
    long long n = gcnt[k];
    if (n > 0) cen[i] = (int)(gsum[i] / n);
    gsum[i] = 0;
    if (i % D == 0) gcnt[k] = 0;
}

void solve(const int* points, const int* centroids_init, int* labels, int* centroids, int N, int K, int D, int iters) {
    static void* scratch = nullptr;
    static size_t cap = 0;
    size_t need = (size_t)K * D * 8 + (size_t)K * 4 + 64;
    if (need > cap) { if (scratch) cudaFree(scratch); cudaMalloc(&scratch, need); cap = need; }
    long long* gsum = static_cast<long long*>(scratch);
    int* gcnt = reinterpret_cast<int*>(gsum + (size_t)K * D);
    cudaMemset(scratch, 0, need);
    cudaMemcpyAsync(centroids, centroids_init, (size_t)K * D * 4, cudaMemcpyDeviceToDevice);
    int Dp = (D + 3) & ~3;
    int blocks = min((N + 1023) / 1024, 66 * 4);
    int chunk = (N + blocks - 1) / blocks;
    blocks = (N + chunk - 1) / chunk;
    for (int it = 0; it < iters; ++it) {
        assign_accumulate<<<blocks, THREADS>>>(points, centroids, labels, gsum, gcnt, N, K, D, Dp, chunk);
        update<<<(K * D + 127) / 128, 128>>>(gsum, gcnt, centroids, K, D);
    }
}
