#include <cuda_runtime.h>

#define B 1024

// Naive: scan-then-propagate. Each block scans 1024 elements with the Hillis-Steele algorithm in shared
// memory (log2(1024) = 10 steps, each step touching every element: O(n log n) work), writes the local scans
// to the output and its total to a side array; the totals are scanned; a last kernel adds each block's
// prefix to its outputs. The output is written twice and read back once: 16 bytes per element.
__global__ void block_scan_hs(const float* input, float* output, float* sums, int N) {
    __shared__ float buf[2][B];
    int i = blockIdx.x * B + threadIdx.x;
    int cur = 0;
    buf[0][threadIdx.x] = i < N ? input[i] : 0.0f;
    __syncthreads();
    for (int off = 1; off < B; off <<= 1) {
        float v = buf[cur][threadIdx.x];
        if (threadIdx.x >= off) v += buf[cur][threadIdx.x - off];
        buf[1 - cur][threadIdx.x] = v;
        cur = 1 - cur;
        __syncthreads();
    }
    if (i < N) output[i] = buf[cur][threadIdx.x];
    if (threadIdx.x == B - 1) sums[blockIdx.x] = buf[cur][B - 1];
}

// ONE block scans the block totals: thread t owns a chunk, scans it, and the chunk totals are scanned with Hillis-Steele.
__global__ void scan_totals(float* sums, int n) {
    __shared__ float buf[2][B];
    int per = (n + B - 1) / B, lo = threadIdx.x * per;
    float run = 0.0f;
    for (int i = lo; i < lo + per && i < n; ++i) run += sums[i];
    int cur = 0;
    buf[0][threadIdx.x] = run;
    __syncthreads();
    for (int off = 1; off < B; off <<= 1) {
        float v = buf[cur][threadIdx.x];
        if (threadIdx.x >= off) v += buf[cur][threadIdx.x - off];
        buf[1 - cur][threadIdx.x] = v;
        cur = 1 - cur;
        __syncthreads();
    }
    float offset = buf[cur][threadIdx.x] - run;        // exclusive prefix of my chunk
    for (int i = lo; i < lo + per && i < n; ++i) { float v = sums[i]; sums[i] = offset; offset += v; }
}

__global__ void add_prefix(float* output, const float* sums, int N) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i < N) output[i] += sums[blockIdx.x];
}

void solve(const float* input, float* output, int N) {
    static float* sums = nullptr;
    static int cap = 0;
    int blocks = (N + B - 1) / B;
    if (blocks > cap) {
        if (sums) cudaFree(sums);
        cudaMalloc(&sums, blocks * sizeof(float));
        cap = blocks;
    }
    block_scan_hs<<<blocks, B>>>(input, output, sums, N);
    scan_totals<<<1, B>>>(sums, blocks);
    add_prefix<<<blocks, B>>>(output, sums, N);
}
