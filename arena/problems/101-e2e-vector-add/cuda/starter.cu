#include <cuda_runtime.h>

__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    // TODO
}

// h_A, h_B, h_C are HOST pointers (pageable memory), N floats each.
// You allocate the device buffers, copy, launch, copy back and free.
void solve(const float* h_A, const float* h_B, float* h_C, int N) {
    // TODO: cudaMalloc x3, cudaMemcpy H2D x2, launch vector_add, cudaMemcpy D2H, cudaFree x3
}
