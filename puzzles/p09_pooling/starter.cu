// Puzzle 09 — Pooling
//
// out[i] = a[i-2] + a[i-1] + a[i]; terms with a negative index count as 0.
// Each input element is used by three outputs, so load it into shared memory once.
// Hint: the block needs 2 extra elements from the PREVIOUS block (a "halo").
//
// TPB (threads per block) is defined by the harness as 8. Do not redefine it.
// Launch: <<<ceil(size / TPB), TPB>>>  (the last block may be partial)

__global__ void pool3(float* out, const float* a, int size) {
    // FILL ME IN (roughly 12 lines)
}
