#include <cuda_runtime.h>

__global__ void hash_chain_kernel(const unsigned int* input, unsigned int* out, int rounds, int N) {
    // TODO: apply `rounds` rounds of FNV-1a to input[i]
}

// input and out are device pointers with N elements.
void solve(const unsigned int* input, unsigned int* out, int rounds, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    hash_chain_kernel<<<blocks, threads>>>(input, out, rounds, N);
}
