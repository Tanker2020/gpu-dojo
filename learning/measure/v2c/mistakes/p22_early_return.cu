// Mistake for p22: threads without a column return before the reductions
// Puzzle 22 — Softmax (reference solution)

// Block-wide reduction of one float per thread. `op == 0` -> max, otherwise sum. Returns the result to EVERY
// thread. `scratch` is a __shared__ float[8] (256 threads = 8 warps).
template <bool IS_MAX>
__device__ float block_reduce(float v, float* scratch) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    // Warp level: a butterfly with XOR leaves the answer in every lane, no broadcast needed.
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, v, offset);
        v = IS_MAX ? fmaxf(v, other) : v + other;
    }
    __syncthreads();                      // the scratch array may still be being read by a previous call
    if (lane == 0) scratch[warp] = v;
    __syncthreads();

    // Block level: every thread folds the 8 warp results (8 reads of the same words: a broadcast, no conflict).
    float r = scratch[0];
    for (int w = 1; w < 8; ++w) r = IS_MAX ? fmaxf(r, scratch[w]) : r + scratch[w];
    return r;
}

__global__ void softmax_rows(float* out, const float* in, int rows, int cols) {
    __shared__ float scratch[8];
    const float* x = in + (size_t)blockIdx.x * cols;
    float* y = out + (size_t)blockIdx.x * cols;
    int t = threadIdx.x;
    if (t >= cols) return;

    // Pass 1: the row maximum. -INFINITY is the identity of max, so threads without data are harmless.
    float m = -INFINITY;
    for (int j = t; j < cols; j += blockDim.x) m = fmaxf(m, x[j]);
    m = block_reduce<true>(m, scratch);

    // Pass 2: exp(x - m) <= 1 can never overflow. Keep the exponentials in `out` (this thread will read back
    // exactly the elements it wrote, so no barrier is needed) and add them up.
    float s = 0.0f;
    for (int j = t; j < cols; j += blockDim.x) {
        float e = expf(x[j] - m);
        y[j] = e;
        s += e;
    }
    s = block_reduce<false>(s, scratch);

    // Pass 3: normalize. One division per row, then multiplications.
    float inv = 1.0f / s;
    for (int j = t; j < cols; j += blockDim.x) y[j] *= inv;
}
