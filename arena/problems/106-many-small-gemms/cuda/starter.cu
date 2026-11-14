#include <cuda_runtime.h>

// TODO: a kernel that computes small matrix products C_i = A_i * B_i.

// All pointers are HOST pointers (pageable memory).
// Matrix i is M_i x K_i (A), K_i x N_i (B), M_i x N_i (C), with (M_i, K_i, N_i) = h_dims[3i .. 3i+2], every dimension 1..32.
// The matrices of each array are packed back to back in row-major order (matrix i starts after all earlier ones).
// Think about how many kernel launches and how many cudaMemcpy calls you need for 10,000 matrices.
void solve(const float* h_A, const float* h_B, float* h_C, const int* h_dims, int count) {
    // TODO
}
