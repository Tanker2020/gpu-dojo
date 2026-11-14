#include <cuda_runtime.h>

#define B 1024

// Naive: the textbook three steps, each in its own kernel and each going through global memory.
//   1. scan_flags:  every block scans the 0/1 flags (x > 0) of its 1024 elements with Hillis-Steele in shared
//                   memory and stores the EXCLUSIVE positions in a full-size int array `pos`, plus its total.
//   2. scan_totals: one block scans the block totals.
//   3. scatter:     element i is kept -> out[pos[i] + block_offset] = input[i].
// It is correct and order-preserving, but it materialises an N-int array, writes it, reads it back, and re-reads
// the input: about 20 bytes of traffic per element instead of 6.
__global__ void scan_flags(const float* input, int* pos, int* sums, int N) {
    __shared__ int buf[2][B];
    int i = blockIdx.x * B + threadIdx.x;
    int flag = i < N && input[i] > 0.0f;
    int cur = 0;
    buf[0][threadIdx.x] = flag;
    __syncthreads();
    for (int off = 1; off < B; off <<= 1) {
        int v = buf[cur][threadIdx.x];
        if (threadIdx.x >= off) v += buf[cur][threadIdx.x - off];
        buf[1 - cur][threadIdx.x] = v;
        cur = 1 - cur;
        __syncthreads();
    }
    if (i < N) pos[i] = buf[cur][threadIdx.x] - flag;           // exclusive position inside the block
    if (threadIdx.x == B - 1) sums[blockIdx.x] = buf[cur][B - 1];
}

__global__ void scan_totals(int* sums, int n, int* count) {
    __shared__ int buf[2][B];
    int per = (n + B - 1) / B, lo = threadIdx.x * per;
    int run = 0;
    for (int i = lo; i < lo + per && i < n; ++i) run += sums[i];
    int cur = 0;
    buf[0][threadIdx.x] = run;
    __syncthreads();
    for (int off = 1; off < B; off <<= 1) {
        int v = buf[cur][threadIdx.x];
        if (threadIdx.x >= off) v += buf[cur][threadIdx.x - off];
        buf[1 - cur][threadIdx.x] = v;
        cur = 1 - cur;
        __syncthreads();
    }
    int offset = buf[cur][threadIdx.x] - run;
    for (int i = lo; i < lo + per && i < n; ++i) { int v = sums[i]; sums[i] = offset; offset += v; }
    if (threadIdx.x == B - 1) *count = buf[cur][B - 1];
}

__global__ void scatter(const float* input, const int* pos, const int* sums, float* out, int N) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i < N && input[i] > 0.0f) out[pos[i] + sums[blockIdx.x]] = input[i];
}

void solve(const float* input, float* out, int* count, int N) {
    static int* pos = nullptr;
    static int* sums = nullptr;
    static int cap = 0;
    int blocks = (N + B - 1) / B;
    if (N > cap) {
        if (pos) { cudaFree(pos); cudaFree(sums); }
        cudaMalloc(&pos, (size_t)N * sizeof(int));
        cudaMalloc(&sums, (size_t)blocks * sizeof(int));
        cap = N;
    }
    scan_flags<<<blocks, B>>>(input, pos, sums, N);
    scan_totals<<<1, B>>>(sums, blocks, count);
    scatter<<<blocks, B>>>(input, pos, sums, out, N);
}
