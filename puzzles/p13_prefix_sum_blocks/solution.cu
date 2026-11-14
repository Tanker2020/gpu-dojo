// Puzzle 13 — Prefix Sum Across Blocks (reference solution)

__global__ void scan_blocks(float* out, const float* a, float* block_sums, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;

    x[t] = (i < size) ? a[i] : 0.0f;
    __syncthreads();

    // Hillis-Steele, exactly as in puzzle 12 (read, sync, write, sync).
    for (int offset = 1; offset < TPB; offset *= 2) {
        float add = 0.0f;
        if (t >= offset) add = x[t - offset];
        __syncthreads();
        if (t >= offset) x[t] += add;
        __syncthreads();
    }

    if (i < size) out[i] = x[t];

    // The last slot holds the whole chunk's sum. Padding elements are 0, so this
    // is also right for a partial last block.
    if (block_sums != nullptr && t == TPB - 1) block_sums[blockIdx.x] = x[t];
}

__global__ void add_offsets(float* out, const float* scanned_sums, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Block 0 needs nothing. Block b adds the total of everything before it.
    // No barrier here, so a plain guard is fine.
    if (blockIdx.x > 0 && i < size) out[i] += scanned_sums[blockIdx.x - 1];
}
