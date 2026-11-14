// Puzzle 11 — 1D Convolution
//
// out[i] = sum over j < b_size (with i + j < a_size) of a[i + j] * b[j]
// `a` is the signal (a_size elements), `b` is the filter (b_size <= MAX_CONV).
// There is one output per input element. Stage the signal tile (with a halo on
// the RIGHT) and the filter in shared memory.
//
// The harness defines TPB (threads per block) = 8 and MAX_CONV = 8. Do not redefine them.
// Launch: <<<ceil(a_size / TPB), TPB>>>  (the last block may be partial)

__global__ void conv1d(float* out, const float* a, const float* b, int a_size, int b_size) {
    // FILL ME IN (roughly 15 lines)
}
