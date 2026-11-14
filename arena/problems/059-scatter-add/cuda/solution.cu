#include <cuda_runtime.h>

// Two strategies, chosen by M.
//  * M <= 12288 (48 KB of floats): every block keeps a PRIVATE copy of the result in shared memory, accumulated with
//    fast shared-memory atomics while the block grid-strides over the updates, and adds that copy into `out` once at
//    the end (M atomics per block, with a modest number of blocks). Contention is local and cheap.
//  * larger M: the copy does not fit, so each update is a global atomicAdd, but duplicates inside a warp are first
//    combined (__match_any_sync, the leader adds up the group's values with shuffles and issues one atomic). That
//    removes the serialization when a few bins receive most of the updates, and costs almost nothing on distinct indices.
#define SMEM_FLOATS 12288

__global__ void scatter_private(const int* __restrict__ idx, const float* __restrict__ val, float* __restrict__ out,
                                int N, int M) {
    extern __shared__ float priv[];
    for (int j = threadIdx.x; j < M; j += blockDim.x) priv[j] = 0.0f;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
        atomicAdd(&priv[idx[i]], val[i]);
    __syncthreads();
    for (int j = threadIdx.x; j < M; j += blockDim.x)
        if (priv[j] != 0.0f) atomicAdd(&out[j], priv[j]);
}

__global__ void scatter_agg(const int* __restrict__ idx, const float* __restrict__ val, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool active = i < N;
    int key = active ? idx[i] : -1;
    float v = active ? val[i] : 0.0f;
    unsigned mask = __match_any_sync(0xffffffffu, key);       // lanes holding the same index
    if (active) {
        float total = 0.0f;
        for (unsigned m = mask; m; m &= m - 1) total += __shfl_sync(mask, v, __ffs(m) - 1);
        if (lane == (int)__ffs(mask) - 1) atomicAdd(&out[key], total);
    }
}

void solve(const int* idx, const float* val, float* out, int N, int M) {
    if (M <= SMEM_FLOATS) {
        int blocks = min((N + 1023) / 1024, 66 * 4);
        scatter_private<<<blocks, 256, M * sizeof(float)>>>(idx, val, out, N, M);
    } else {
        scatter_agg<<<(N + 255) / 256, 256>>>(idx, val, out, N);
    }
}
