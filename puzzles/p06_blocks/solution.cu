// Puzzle 06 — Blocks (reference solution)

__global__ void add_ten_blocks(float* out, const float* a, int size) {
    // Which element am I? Skip over all earlier blocks, then add my place in my block.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The grid is rounded up to a whole number of blocks, so the tail may overshoot.
    if (i < size) {
        out[i] = a[i] + 10.0f;
    }
}
