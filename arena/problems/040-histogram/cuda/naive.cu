#include <cuda_runtime.h>

// Naive: one thread per element, one global atomicAdd per element straight into the output histogram.
// When many elements share a bin, all of those atomics are serialized on the same address in the L2.
__global__ void histogram_kernel(const int* input, int* hist, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(&hist[input[i]], 1);
}

void solve(const int* input, int* hist, int N, int B) {
    cudaMemset(hist, 0, B * sizeof(int));
    histogram_kernel<<<(N + 255) / 256, 256>>>(input, hist, N);
}
