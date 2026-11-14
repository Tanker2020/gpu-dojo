// Puzzle 08 — Shared Reverse (reference solution)

__global__ void block_reverse(float* out, const float* a, int size) {
    // One tile per block. Every block gets its own private copy of this array.
    __shared__ float tile[TPB];

    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;

    // Phase 1: each thread loads ONE element (guarded: the barrier below is not).
    if (i < size) tile[t] = a[i];

    // The barrier. Without it, thread t could read tile[TPB-1-t] before the
    // thread that owns that slot has written it. All threads reach this line.
    __syncthreads();

    // Phase 2: read a slot that some OTHER thread wrote.
    if (i < size) out[i] = tile[TPB - 1 - t];
}
