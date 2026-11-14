// Puzzle 05 — Broadcast (reference solution)

__global__ void broadcast_add(float* out, const float* a, const float* b, int size) {
    int col = threadIdx.x;
    int row = threadIdx.y;
    if (row < size && col < size) {
        // a has `size` elements (indexed by column), b has `size` elements
        // (indexed by row); each is re-read by `size` different threads.
        out[row * size + col] = a[col] + b[row];
    }
}
