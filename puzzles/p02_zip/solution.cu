// Puzzle 02 — Zip (reference solution)
//
// Still one block with exactly one thread per element, so threadIdx.x is the
// element index. Every thread does the same thing to different data (SIMT).

__global__ void vector_add(float* out, const float* a, const float* b, int size) {
    int i = threadIdx.x;
    // Two loads and one store per thread: very little arithmetic compared with
    // the memory traffic, which is why this kind of kernel is memory-bound.
    out[i] = a[i] + b[i];
}
