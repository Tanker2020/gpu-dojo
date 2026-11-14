// A correct solution for p19 that uses one atomic per warp (ballot, popcount, atomic by the lowest kept lane, shuffle)
__global__ void filter_positive(float* out, int* count, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    float v = (i < size) ? a[i] : 0.0f;
    bool keep = v > 0.0f;
    unsigned mask = __ballot_sync(0xffffffffu, keep);
    int rank = __popc(mask & ((1u << lane) - 1u));
    int base = 0;
    if (mask != 0) {
        int leader = __ffs(mask) - 1;
        if (lane == leader) base = atomicAdd(count, __popc(mask));
        base = __shfl_sync(0xffffffffu, base, leader);
    }
    if (keep) out[base + rank] = v;
}

