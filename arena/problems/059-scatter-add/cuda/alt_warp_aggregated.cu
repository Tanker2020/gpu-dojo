#include <cuda_runtime.h>

// Warp-aggregated atomics. The 32 lanes of a warp find the lanes that hold the same index (__match_any_sync), the
// leader of each group adds up the group's values with shuffles and issues ONE atomicAdd. With many duplicates
// the number of atomics drops by the group size; with all-distinct indices it costs a few extra instructions.
__global__ void scatter_agg(const int* __restrict__ idx, const float* __restrict__ val, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool active = i < N;
    int key = active ? idx[i] : -1;
    float v = active ? val[i] : 0.0f;
    unsigned mask = __match_any_sync(0xffffffffu, key);
    if (active) {
        unsigned leader = __ffs(mask) - 1;
        float sum = v;
        unsigned rest = mask & ~(1u << lane);
        // add the values of the other lanes of the group into the leader
        float total = 0.0f;
        unsigned m = mask;
        while (m) {
            int src = __ffs(m) - 1;
            m &= m - 1;
            total += __shfl_sync(mask, v, src);
        }
        (void)sum; (void)rest;
        if (lane == (int)leader) atomicAdd(&out[key], total);
    }
}

void solve(const int* idx, const float* val, float* out, int N, int M) {
    scatter_agg<<<(N + 255) / 256, 256>>>(idx, val, out, N);
}
