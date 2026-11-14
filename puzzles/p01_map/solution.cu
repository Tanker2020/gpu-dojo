// Puzzle 01 — Map (reference solution)
//
// One block, one thread per element: the thread index *is* the element index.

__global__ void add_ten(float* out, const float* a, int size) {
    int i = threadIdx.x;
    out[i] = a[i] + 10.0f;
}
