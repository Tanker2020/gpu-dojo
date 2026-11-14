#include <cuda_runtime.h>

#define BLK 1024

// Naive: scan-then-propagate with a Hillis-Steele scan of affine maps (A, B) in shared memory (log2(1024) = 10 steps, each
// touching every element). Pass 1 writes each block's local scan (h with a zero carry-in, plus the local A prefix) and the
// block totals; pass 2 scans the totals; pass 3 patches every element: h = A_local * carry + h_local.
// Traffic: 8 (read) + 8 (write h and A) + 8 (read them again) + 4 (write h) = 28 bytes per element, against 12 for the
// single-pass scan.
struct Aff { float A, B; };
__device__ __forceinline__ Aff then(Aff first, Aff second) { return {second.A * first.A, second.A * first.B + second.B}; }

__global__ void block_scan(const float* a, const float* b, float* h, float* la, float* tA, float* tB, int N) {
    __shared__ Aff buf[2][BLK];
    int i = blockIdx.x * BLK + threadIdx.x;
    int cur = 0;
    buf[0][threadIdx.x] = i < N ? Aff{a[i], b[i]} : Aff{1.0f, 0.0f};
    __syncthreads();
    for (int off = 1; off < BLK; off <<= 1) {
        Aff v = buf[cur][threadIdx.x];
        if (threadIdx.x >= off) v = then(buf[cur][threadIdx.x - off], v);
        buf[1 - cur][threadIdx.x] = v;
        cur = 1 - cur;
        __syncthreads();
    }
    Aff v = buf[cur][threadIdx.x];
    if (i < N) { h[i] = v.B; la[i] = v.A; }
    if (threadIdx.x == BLK - 1) { tA[blockIdx.x] = v.A; tB[blockIdx.x] = v.B; }
}

// ONE block turns the block totals into carries: carry[k] = h at the end of block k-1 (0 for block 0).
__global__ void scan_totals(float* tA, float* tB, int n) {
    __shared__ Aff buf[2][BLK];
    int per = (n + BLK - 1) / BLK, lo = threadIdx.x * per;
    Aff run = {1.0f, 0.0f};
    for (int i = lo; i < lo + per && i < n; ++i) run = then(run, Aff{tA[i], tB[i]});
    int cur = 0;
    buf[0][threadIdx.x] = run;
    __syncthreads();
    for (int off = 1; off < BLK; off <<= 1) {
        Aff v = buf[cur][threadIdx.x];
        if (threadIdx.x >= off) v = then(buf[cur][threadIdx.x - off], v);
        buf[1 - cur][threadIdx.x] = v;
        cur = 1 - cur;
        __syncthreads();
    }
    // exclusive prefix of my chunk: everything before it. Recompute it as the inclusive result of the previous thread.
    Aff before = threadIdx.x ? buf[cur][threadIdx.x - 1] : Aff{1.0f, 0.0f};
    float carry = before.B;                              // map applied to h = 0
    for (int i = lo; i < lo + per && i < n; ++i) {
        Aff t = {tA[i], tB[i]};
        tA[i] = carry;                                   // carry into block i
        carry = t.A * carry + t.B;
    }
}

__global__ void patch(float* h, const float* la, const float* carry, int N) {
    int i = blockIdx.x * BLK + threadIdx.x;
    if (i < N) h[i] = la[i] * carry[blockIdx.x] + h[i];
}

void solve(const float* a, const float* b, float* h, int N) {
    int blocks = (N + BLK - 1) / BLK;
    float *la, *tA, *tB;
    cudaMalloc(&la, (size_t)N * sizeof(float));
    cudaMalloc(&tA, (size_t)blocks * sizeof(float));
    cudaMalloc(&tB, (size_t)blocks * sizeof(float));
    block_scan<<<blocks, BLK>>>(a, b, h, la, tA, tB, N);
    scan_totals<<<1, BLK>>>(tA, tB, blocks);
    patch<<<blocks, BLK>>>(h, la, tA, N);
    cudaFree(la); cudaFree(tA); cudaFree(tB);
}
