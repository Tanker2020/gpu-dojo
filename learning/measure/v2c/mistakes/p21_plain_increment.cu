// Mistake for p21: local[x] += 1 with no atomic
// Puzzle 21 — Histogram (reference solution): privatization

__global__ void histogram(unsigned int* bins, const unsigned char* data, int size) {
    // One private histogram per block, in shared memory. Atomics on shared memory are much cheaper than
    // atomics on global memory and, more importantly, only the 256 threads of THIS block compete for them.
    __shared__ unsigned int local[256];

    int t = threadIdx.x;
    local[t] = 0;                       // blockDim.x == 256 == number of bins: one bin per thread
    __syncthreads();                    // everyone's zero must be visible before anyone counts

    // Grid-stride loop (the grid is capped at 512 blocks).
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + t; i < size; i += stride)
        local[data[i]] += 1u;
    __syncthreads();                    // all counting is done before we read the totals

    // Merge: 256 global atomics per block, instead of one per element.
    if (local[t] != 0) atomicAdd(&bins[t], local[t]);
}
