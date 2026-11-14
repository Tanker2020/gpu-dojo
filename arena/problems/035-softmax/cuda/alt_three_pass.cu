#include <cuda_runtime.h>

#define THREADS 256
#define MAX_BLOCKS 1024

// Alternative: the classic three passes with atomics and no scratch pairs.
//   1. max: each block takes the max of a slice, then one atomicMax on an order-preserving integer key
//   2. sum: each block sums exp(x - max) over a slice, then one atomicAdd of the block total
//   3. write the outputs
// The input is read THREE times (16 bytes per element in total instead of 12).
__device__ __forceinline__ unsigned int float_key(float f) {
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float key_float(unsigned int k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ float block_reduce_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    __shared__ float w[THREADS / 32];
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < THREADS / 32 ? w[threadIdx.x] : -INFINITY;
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    }
    return v;
}
__device__ __forceinline__ float block_reduce_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    __shared__ float w[THREADS / 32];
    __syncthreads();                                     // w is reused after block_reduce_max
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < THREADS / 32 ? w[threadIdx.x] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    }
    return v;
}

__global__ void k_max(const float* input, unsigned int* maxkey, int N) {
    float m = -INFINITY;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) m = fmaxf(m, input[i]);
    m = block_reduce_max(m);
    if (threadIdx.x == 0) atomicMax(maxkey, float_key(m));
}
__global__ void k_sum(const float* input, const unsigned int* maxkey, float* sum, int N) {
    float mx = key_float(*maxkey), s = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) s += expf(input[i] - mx);
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) atomicAdd(sum, s);
}
__global__ void k_write(const float* input, float* output, const unsigned int* maxkey, const float* sum, int N) {
    float mx = key_float(*maxkey), inv = 1.0f / *sum;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) output[i] = expf(input[i] - mx) * inv;
}

void solve(const float* input, float* output, int N) {
    static unsigned int* scratch = nullptr;              // [0] = max key, [1] = sum (as float bits)
    if (!scratch) cudaMalloc(&scratch, 2 * sizeof(unsigned int));
    int blocks = (N + THREADS * 4 - 1) / (THREADS * 4);
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    if (blocks < 1) blocks = 1;
    cudaMemset(scratch, 0, 2 * sizeof(unsigned int));    // key 0 is below every float key; 0.0f bits = 0
    k_max<<<blocks, THREADS>>>(input, scratch, N);
    k_sum<<<blocks, THREADS>>>(input, scratch, reinterpret_cast<float*>(scratch + 1), N);
    k_write<<<blocks, THREADS>>>(input, output, scratch, reinterpret_cast<float*>(scratch + 1), N);
}
