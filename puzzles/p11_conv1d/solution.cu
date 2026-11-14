// Puzzle 11 — 1D Convolution (reference solution)

__global__ void conv1d(float* out, const float* a, const float* b, int a_size, int b_size) {
    // The block's own TPB elements plus a halo of MAX_CONV-1 elements to the right.
    __shared__ float tile[TPB + MAX_CONV - 1];
    // The filter is tiny and every thread reads all of it: load it once per block.
    __shared__ float filt[MAX_CONV];

    int t = threadIdx.x;
    int start = blockIdx.x * blockDim.x;
    int i = start + t;

    tile[t] = (i < a_size) ? a[i] : 0.0f;

    // Threads 0..MAX_CONV-2 fetch the right halo: slots TPB .. TPB+MAX_CONV-2.
    // (This works because MAX_CONV-1 <= TPB; otherwise we would need a loop.)
    if (t < MAX_CONV - 1) {
        int g = start + TPB + t;
        tile[TPB + t] = (g < a_size) ? a[g] : 0.0f;
    }

    if (t < MAX_CONV) filt[t] = (t < b_size) ? b[t] : 0.0f;

    __syncthreads();   // unconditional: everybody arrives, then everybody reads

    if (i < a_size) {
        float acc = 0.0f;
        for (int j = 0; j < b_size; ++j) acc += filt[j] * tile[t + j];
        out[i] = acc;
    }
}
