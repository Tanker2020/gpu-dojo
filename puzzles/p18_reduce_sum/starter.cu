// Puzzle 18 — Reduce Sum
//
// Sum all `size` floats of `a` into the single float out[0]. The harness zeroes `out` first,
// so you may add to it with atomicAdd.
//
// Launch: block 256 threads, grid = min(ceil(size / 256), 1024) blocks. For large inputs
// the grid is SMALLER than the number of elements, so each thread must handle several elements
// (a grid-stride loop).
//
// Plan: private sum per thread -> warp shuffle -> shared memory across the block's warps ->
// ONE atomicAdd per block. (Float addition is not associative: the last bits of the result
// can differ from run to run. The checker allows for that.)

__global__ void reduce_sum(float* out, const float* a, int size) {
    // FILL ME IN (roughly 20 lines)
}
