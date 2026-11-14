// Mistake for p19: threads past the end return before the ballot and the barriers
// Puzzle 19 — Filter (stream compaction), reference solution: block-aggregated atomics.
//
// Step 1 (warp): ballot + popc give every kept element its rank inside its warp, and the warp's count.
// Step 2 (block): the 8 warp counts are turned into per-warp offsets in shared memory.
// Step 3 (grid): ONE atomicAdd per block reserves the block's whole range in `out`.

__global__ void filter_positive(float* out, int* count, const float* a, int size) {
    __shared__ int warp_offset[8];     // 256 threads = 8 warps: first the counts, then the exclusive offsets
    __shared__ int block_base;         // where this block's range starts inside `out`

    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int i = blockIdx.x * blockDim.x + t;

    // Out-of-range threads read nothing and keep nothing, but stay alive: the ballot needs the full warp
    // and the barriers below need every thread of the block.
    if (i >= size) return;
    float v = a[i];
    bool keep = v > 0.0f;

    // Bit L of `mask` is set when lane L keeps its element (the same word in all 32 lanes).
    unsigned mask = __ballot_sync(0xffffffffu, keep);
    int rank = __popc(mask & ((1u << lane) - 1u));   // kept elements in lower lanes of my warp
    if (lane == 0) warp_offset[warp] = __popc(mask);  // how many this warp keeps
    __syncthreads();

    // One thread turns the 8 counts into exclusive offsets and reserves the block's range with one atomic.
    if (t == 0) {
        int total = 0;
        for (int w = 0; w < 8; ++w) {
            int c = warp_offset[w];
            warp_offset[w] = total;
            total += c;
        }
        block_base = total ? atomicAdd(count, total) : 0;
    }
    __syncthreads();

    // Final slot = block's start + my warp's offset in the block + my rank in the warp.
    if (keep) out[block_base + warp_offset[warp] + rank] = v;
}
