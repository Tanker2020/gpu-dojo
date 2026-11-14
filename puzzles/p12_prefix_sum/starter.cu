// Puzzle 12 — Prefix Sum
//
// Inclusive scan: out[i] = a[0] + a[1] + ... + a[i], for i < size.
// A single block of TPB threads, and size <= TPB. No atomics.
// Use Hillis-Steele in shared memory and be careful about who reads what, when.
//
// TPB (threads per block) is defined by the harness as 256. Do not redefine it.
// Launch: <<<1, TPB>>>

__global__ void prefix_sum_block(float* out, const float* a, int size) {
    // FILL ME IN (roughly 18 lines)
}
