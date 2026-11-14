// Puzzle 14 — Row Sum (reference solution)

__global__ void row_sum(float* out, const float* a, int rows, int cols) {
    __shared__ float partial[TPB];
    int t = threadIdx.x;
    int row = blockIdx.x;   // one block per row

    // Block-stride loop: thread t handles columns t, t+TPB, t+2*TPB, ...
    // Neighbouring threads touch neighbouring addresses in every iteration.
    float sum = 0.0f;
    if (row < rows) {
        const float* r = a + (size_t)row * cols;
        for (int c = t; c < cols; c += TPB) sum += r[c];
    }
    partial[t] = sum;
    __syncthreads();

    // Tree reduction (puzzle 10).
    for (int stride = TPB / 2; stride > 0; stride /= 2) {
        if (t < stride) partial[t] += partial[t + stride];
        __syncthreads();
    }

    if (t == 0 && row < rows) out[row] = partial[0];
}
