// Mistake for p18: lanes 8 to 31 read warp_sums[lane] past the end of the array
// Puzzle 18 — Reduce Sum (reference solution)

__global__ void reduce_sum(float* out, const float* a, int size) {
    __shared__ float warp_sums[8];            // 256 threads = 8 warps

    int t = threadIdx.x;
    int lane = t & 31, warp = t >> 5;

    // 1. Grid-stride loop: the whole grid advances through the array together, so any size works
    //    with a fixed (capped) number of blocks. Neighbouring threads read neighbouring floats
    //    (coalesced) and each thread keeps a private running sum in a register.
    float sum = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + t; i < size; i += stride) sum += a[i];

    // 2. Warp level: shuffle tree, registers only.
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    // 3. Block level: lane 0 of each warp parks its partial sum; the first warp adds the 8 of them.
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = warp_sums[lane];
        for (int offset = 4; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        // 4. Grid level: ONE atomic per block (at most 1024 in total) instead of one per element.
        if (lane == 0) atomicAdd(out, sum);
    }
}
