#include <cuda_runtime.h>

#define THREADS 256
#define MAX_BLOCKS 1024

// Alternative: no scratch buffer and no second kernel. The output is zeroed with cudaMemset and each
// block adds its partial sum with ONE atomicAdd. The order of the atomics varies from run to run, so
// the last bits of the result differ slightly between runs (floating-point addition is not associative).
__global__ void sum_atomic(const float* input, float* output, int N) {
    float sum = 0.f;
    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N / 4;
    const float4* in4 = reinterpret_cast<const float4*>(input);
    for (int i = tid; i < n4; i += stride) {
        float4 v = in4[i];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    for (int i = n4 * 4 + tid; i < N; i += stride) sum += input[i];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float warp_sums[THREADS / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < THREADS / 32 ? warp_sums[lane] : 0.f;
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) atomicAdd(output, sum);
    }
}

void solve(const float* input, float* output, int N) {
    int blocks = (N + THREADS * 4 - 1) / (THREADS * 4);
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    if (blocks < 1) blocks = 1;
    cudaMemset(output, 0, sizeof(float));
    sum_atomic<<<blocks, THREADS>>>(input, output, N);
}
