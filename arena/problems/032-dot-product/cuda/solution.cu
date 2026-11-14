#include <cuda_runtime.h>

#define THREADS 256
#define MAX_BLOCKS 1024

// Reduces `sum` over the 256 threads of a block with warp shuffles and an 8-entry shared array.
// The result is valid in thread 0.
__device__ __forceinline__ float block_sum(float sum) {
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float warp_sums[THREADS / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < THREADS / 32 ? warp_sums[lane] : 0.f;
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    }
    return sum;
}

// Pass 1: every block reduces a slice of A.*B to one partial sum. Each thread accumulates many products
// (grid-stride loop, float4 loads from both inputs); the block then combines the thread sums.
__global__ void dot_partial(const float* A, const float* B, float* partial, int N) {
    float sum = 0.f;
    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N / 4;
    const float4* a4 = reinterpret_cast<const float4*>(A);   // device pointers are 16-byte aligned
    const float4* b4 = reinterpret_cast<const float4*>(B);
    for (int i = tid; i < n4; i += stride) {
        float4 a = a4[i], b = b4[i];
        sum += (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
    }
    for (int i = n4 * 4 + tid; i < N; i += stride) sum += A[i] * B[i];   // the last N % 4 elements
    sum = block_sum(sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

// Pass 2: one block adds up the (at most 1024) partial sums.
__global__ void dot_final(const float* partial, float* output, int n) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += partial[i];
    sum = block_sum(sum);
    if (threadIdx.x == 0) output[0] = sum;
}

void solve(const float* A, const float* B, float* output, int N) {
    static float* partial = nullptr;                 // allocated once, reused by every call
    if (!partial) cudaMalloc(&partial, MAX_BLOCKS * sizeof(float));
    int blocks = (N + THREADS * 4 - 1) / (THREADS * 4);
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    if (blocks < 1) blocks = 1;
    dot_partial<<<blocks, THREADS>>>(A, B, partial, N);
    dot_final<<<1, THREADS>>>(partial, output, blocks);
}
