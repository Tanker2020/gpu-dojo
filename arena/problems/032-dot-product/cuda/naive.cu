#include <cuda_runtime.h>

#define THREADS 256

// Naive: "map, then reduce" as two separate steps. Kernel 1 writes the products to a temporary array
// (N floats written, then read back); kernel 2 sums them. Correct, but the temporary costs 8 extra
// bytes of DRAM traffic per element (4 written + 4 read): 16 bytes per element instead of 8.
__global__ void multiply(const float* A, const float* B, float* C, int N) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) C[i] = A[i] * B[i];
}

__global__ void sum_partial(const float* C, float* partial, int N) {
    float sum = 0.f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) sum += C[i];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float ws[THREADS / 32];
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = threadIdx.x < THREADS / 32 ? ws[threadIdx.x] : 0.f;
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (threadIdx.x == 0) partial[blockIdx.x] = sum;
    }
}

__global__ void sum_final(const float* partial, float* output, int n) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += partial[i];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float ws[THREADS / 32];
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = threadIdx.x < THREADS / 32 ? ws[threadIdx.x] : 0.f;
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (threadIdx.x == 0) output[0] = sum;
    }
}

void solve(const float* A, const float* B, float* output, int N) {
    static float* tmp = nullptr;       // temporary for the products, grown when a larger N appears
    static size_t cap = 0;
    static float* partial = nullptr;
    if ((size_t)N > cap) {
        if (tmp) cudaFree(tmp);
        cudaMalloc(&tmp, (size_t)N * sizeof(float));
        cap = N;
    }
    if (!partial) cudaMalloc(&partial, 1024 * sizeof(float));
    multiply<<<1024, THREADS>>>(A, B, tmp, N);
    sum_partial<<<1024, THREADS>>>(tmp, partial, N);
    sum_final<<<1, THREADS>>>(partial, output, 1024);
}
