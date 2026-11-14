#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// ids: T ints, table: V x D floats (row-major), out: T x D floats (uninitialized).
// out[t][d] = table[ids[t]][d]; a negative id is a padding token and gives a row of zeros (do not read the table).
void solve(const int* ids, const float* table, float* out, int T, int V, int D) {
    // TODO: launch your kernel(s)
}
