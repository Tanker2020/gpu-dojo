// Puzzle 10 — Dot Product (reference solution)

__global__ void dot(float* out, const float* a, const float* b, int size) {
    __shared__ float partial[TPB];
    int t = threadIdx.x;

    // Step 1: every thread produces one product. Threads beyond `size` store 0,
    // the identity of addition, so they can take part in the tree harmlessly.
    partial[t] = (t < size) ? a[t] * b[t] : 0.0f;
    __syncthreads();   // make all products visible before anyone reads a neighbour's

    // Step 2: tree reduction. Each round, the lower half adds in the upper half.
    //   stride 128: partial[0..127]  += partial[128..255]
    //   stride  64: partial[0..63]   += partial[64..127]   ... down to stride 1.
    for (int stride = TPB / 2; stride > 0; stride /= 2) {
        if (t < stride) {                 // only the WORK is conditional ...
            partial[t] += partial[t + stride];
        }
        __syncthreads();                  // ... the barrier is reached by everybody
    }

    // Thread 0 now holds the total.
    if (t == 0) out[0] = partial[0];
}
