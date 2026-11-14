// Puzzle 08 — Shared Reverse
//
// Reverse every TPB-sized chunk of `a`:  out[blk*TPB + t] = a[blk*TPB + (TPB-1-t)].
// Do it by staging the chunk in shared memory, so that each thread writes a value
// that a DIFFERENT thread loaded. The size is a multiple of TPB.
//
// TPB (threads per block) is defined by the harness as 8. Do not redefine it.
// Launch: <<<size / TPB, TPB>>>

__global__ void block_reverse(float* out, const float* a, int size) {
    // FILL ME IN (roughly 6 lines)
}
