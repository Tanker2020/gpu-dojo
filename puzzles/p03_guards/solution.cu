// Puzzle 03 — Guards (reference solution)

__global__ void add_ten_guarded(float* out, const float* a, int size) {
    int i = threadIdx.x;
    // Threads size..threads-1 exist but own no data. Guard the whole body so
    // they neither read a[i] nor write out[i] past the end of the buffers.
    if (i < size) {
        out[i] = a[i] + 10.0f;
    }
}
