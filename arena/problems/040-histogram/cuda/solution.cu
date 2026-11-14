#include <cuda_runtime.h>

#define THREADS 256
#define BLOCKS_PER_SM 8

// Privatized histogram: each block counts into B bins of SHARED memory (fast atomics, a few cycles even
// when threads collide), then adds its non-zero bins to the global histogram, one atomic per bin per block.
__global__ void histogram_kernel(const int* input, int* hist, int N, int B) {
    extern __shared__ int local[];                       // B ints
    for (int b = threadIdx.x; b < B; b += blockDim.x) local[b] = 0;
    __syncthreads();

    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N / 4;
    const int4* in4 = reinterpret_cast<const int4*>(input);   // device pointers are 16-byte aligned
    for (int i = tid; i < n4; i += stride) {
        int4 v = in4[i];
        atomicAdd(&local[v.x], 1);
        atomicAdd(&local[v.y], 1);
        atomicAdd(&local[v.z], 1);
        atomicAdd(&local[v.w], 1);
    }
    for (int i = n4 * 4 + tid; i < N; i += stride) atomicAdd(&local[input[i]], 1);   // the last N % 4 elements
    __syncthreads();

    for (int b = threadIdx.x; b < B; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
}

void solve(const int* input, int* hist, int N, int B) {
    static int num_sms = 0;
    if (!num_sms) cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks = num_sms * BLOCKS_PER_SM;
    int needed = (N + THREADS * 4 - 1) / (THREADS * 4);
    if (blocks > needed) blocks = needed;
    if (blocks < 1) blocks = 1;
    cudaMemset(hist, 0, B * sizeof(int));
    histogram_kernel<<<blocks, THREADS, B * sizeof(int)>>>(input, hist, N, B);
}
