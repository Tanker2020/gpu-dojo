#include <cuda_runtime.h>
#include <cstdint>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// X: M x N floats (row-major). For every row r:  scale[r] = absmax(row r) / 127   (0 for an all-zero row)
//   Q[r][j] = clamp(round_half_to_even(X[r][j] / scale[r]), -127, 127)            (0 for an all-zero row)
void solve(const float* X, int8_t* Q, float* scale, int M, int N) {
    // TODO: launch your kernel(s)
}
