// Puzzle 17 — Warp Sum
//
// `a` has `size` floats. Every warp (32 consecutive threads of a block) sums its 32 consecutive
// elements of `a` (elements past the end count as 0). Lane 0 of each warp writes the warp's sum to
// out[global_warp_id], where global_warp_id = global_thread_index / 32.
// The output has ceil(size / 32) elements.
//
// Launch: block 256 threads (8 warps), grid ceil(size / 256).
// Use warp shuffles: no __shared__ memory allowed.
// Every lane of a warp must take part in the shuffle, even lanes whose element is out of range.

__global__ void warp_sum(float* out, const float* a, int size) {
    // FILL ME IN (roughly 10 lines)
}
