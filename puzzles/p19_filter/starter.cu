// Puzzle 19 — Filter (stream compaction)
//
// Copy every element of `a` that is > 0 into `out`, packed at the front, in ANY order.
// `*count` is zeroed by the harness; when the kernel finishes it must hold the number of elements
// written. `out` has room for `size` floats.
//
// The checker sorts out[0 .. *count) and compares it with the sorted expected values.
//
// Launch: block 256 threads (8 warps), grid ceil(size / 256).
// Goal: do NOT issue one atomic per kept element. Use __ballot_sync / __popc so that threads
// know their slot without talking to global memory, and reserve space for a whole warp (or better,
// a whole block) with a single atomicAdd.

__global__ void filter_positive(float* out, int* count, const float* a, int size) {
    // FILL ME IN (roughly 15-25 lines)
}
