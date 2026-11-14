// Puzzle 06 — Blocks
//
// Add 10 to every element of `a`, for arrays much larger than one block.
// The harness launches <<<ceil(size / blockSize), blockSize>>> where the block size
// differs per test, so read it from blockDim.x rather than assuming a number.
// The last block may contain threads with no element.

__global__ void add_ten_blocks(float* out, const float* a, int size) {
    // FILL ME IN (roughly 4 lines)
}
