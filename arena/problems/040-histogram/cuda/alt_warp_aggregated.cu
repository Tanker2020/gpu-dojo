#include <cuda_runtime.h>

#define THREADS 256
#define BLOCKS_PER_SM 8

// Alternative: warp-aggregated shared-memory atomics. __match_any_sync groups the lanes of a warp that
// hold the same bin; only the lowest lane of each group performs one atomicAdd of the group size.
// With every element in one bin that turns 32 serialized increments into 1. With uniform data it only
// adds work. Measured on this GPU it does not beat the plain version, because the shared-memory atomic
// unit already copes with the collisions.
__device__ __forceinline__ void add_aggregated(int* local, int v) {
    unsigned peers = __match_any_sync(__activemask(), v);   // only the lanes that are here
    int leader = __ffs(peers) - 1;
    if ((threadIdx.x & 31) == leader) atomicAdd(&local[v], __popc(peers));
}

__global__ void histogram_kernel(const int* input, int* hist, int N, int B) {
    extern __shared__ int local[];
    for (int b = threadIdx.x; b < B; b += blockDim.x) local[b] = 0;
    __syncthreads();

    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N / 4;
    const int4* in4 = reinterpret_cast<const int4*>(input);
    // The loop bound is the same for the whole warp (it depends only on the block), and the work sits
    // behind an `if` inside the loop, so the lanes that reach the aggregation are exactly the active ones.
    for (int i0 = blockIdx.x * blockDim.x; i0 < n4; i0 += stride) {
        int i = i0 + threadIdx.x;
        if (i < n4) {
            int4 v = in4[i];
            add_aggregated(local, v.x);
            add_aggregated(local, v.y);
            add_aggregated(local, v.z);
            add_aggregated(local, v.w);
        }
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
