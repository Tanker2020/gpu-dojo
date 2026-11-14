#include <cuda_runtime.h>

// The matrix is one contiguous block: let the copy engine do the work.
void solve(const float* input, float* output, int M, int N) {
    cudaMemcpy(output, input, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToDevice);
}
