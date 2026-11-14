#include <cuda_runtime.h>

#define THREADS 256
#define MAX_BLOCKS 1024

// Pass 1: every block reduces a slice of the input to one partial sum.
//  - each thread accumulates many elements with a grid-stride loop of float4 loads (all the DRAM traffic),
//  - the block combines thread sums with warp shuffles, then warp sums through a tiny shared array.
__global__ void partial_sums(const float* input, float* partial, int N) {
    float sum = 0.f;
    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N / 4;
    const float4* in4 = reinterpret_cast<const float4*>(input);   // device pointers are 16-byte aligned
    for (int i = tid; i < n4; i += stride) {
        float4 v = in4[i];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    for (int i = n4 * 4 + tid; i < N; i += stride) sum += input[i];   // tail (< 4 elements per ... thread range)

    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float warp_sums[THREADS / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < THREADS / 32 ? warp_sums[lane] : 0.f;
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) partial[blockIdx.x] = sum;
    }
}

// Pass 2: one block adds up the (at most 1024) partial sums.
__global__ void final_sum(const float* partial, float* output, int n) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += partial[i];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float warp_sums[THREADS / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < THREADS / 32 ? warp_sums[lane] : 0.f;
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) output[0] = sum;
    }
}

void solve(const float* input, float* output, int N) {
    // Scratch space for the partial sums. cudaMalloc/cudaFree are expensive (they synchronize), so
    // allocate once and reuse the buffer across calls.
    static float* partial = nullptr;
    if (!partial) cudaMalloc(&partial, MAX_BLOCKS * sizeof(float));
    int blocks = (N + THREADS * 4 - 1) / (THREADS * 4);
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    if (blocks < 1) blocks = 1;
    partial_sums<<<blocks, THREADS>>>(input, partial, N);
    final_sum<<<1, THREADS>>>(partial, output, blocks);
}
