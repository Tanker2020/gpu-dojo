#include <cuda_runtime.h>

// In-place reversal: one thread per PAIR (i, N-1-i). Each element is read once and written once,
// no scratch memory is needed. Consecutive threads read consecutive addresses at the front and
// consecutive (descending) addresses at the back, so both halves are fully coalesced.
__global__ void reverse_kernel(float* data, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = N - 1 - i;
    if (i < j) {
        float a = data[i], b = data[j];
        data[i] = b;
        data[j] = a;
    }
}

void solve(float* data, int N) {
    if (N < 2) return;   // nothing to swap; a launch with zero blocks would be an error
    int threads = 256;
    int blocks = (N / 2 + threads - 1) / threads;
    reverse_kernel<<<blocks, threads>>>(data, N);
}
