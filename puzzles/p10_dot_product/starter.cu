// Puzzle 10 — Dot Product
//
// out[0] = sum over i < size of a[i] * b[i].
// One block of TPB threads does the whole job, and size <= TPB.
// Use a tree reduction in shared memory. No atomics.
//
// TPB (threads per block) is defined by the harness as 256. Do not redefine it.
// Launch: <<<1, TPB>>>

__global__ void dot(float* out, const float* a, const float* b, int size) {
    // FILL ME IN (roughly 15 lines)
}
