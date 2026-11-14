// Puzzle 12 — Prefix Sum (reference solution): Hillis-Steele, in place.

__global__ void prefix_sum_block(float* out, const float* a, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x;

    x[t] = (t < size) ? a[t] : 0.0f;   // pad with the identity element
    __syncthreads();

    for (int offset = 1; offset < TPB; offset *= 2) {
        // READ phase: fetch the neighbour's old value into a register.
        float add = 0.0f;
        if (t >= offset) add = x[t - offset];

        // Everybody must finish reading before anybody overwrites a slot.
        // Without this barrier thread t could write x[t] while thread t+offset
        // is still about to read the OLD x[t]: a write-after-read race.
        __syncthreads();

        // WRITE phase.
        if (t >= offset) x[t] += add;

        // And the next round's reads must see all of this round's writes.
        __syncthreads();
    }

    if (t < size) out[t] = x[t];
}
