#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// pos: N bodies as (x, y, z, mass), 4 floats each (16-byte aligned). acc: N x 3 floats (uninitialized).
// acc[i] = sum_j m_j * (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2)   (G = 1; the j = i term is 0).
void solve(const float* pos, float* acc, int N, float eps) {
    // TODO: launch your kernel(s)
}
