#include <cuda_runtime.h>

// One kernel launch per round: the whole array travels through DRAM `rounds` times.
__global__ void hash_round_kernel(const unsigned int* in, unsigned int* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        unsigned int v = in[i], h = 2166136261u;
        for (int k = 0; k < 4; ++k) { h ^= (v >> (8 * k)) & 0xFFu; h *= 16777619u; }
        out[i] = h;
    }
}

__global__ void copy_kernel(const unsigned int* in, unsigned int* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = in[i];
}

void solve(const unsigned int* input, unsigned int* out, int rounds, int N) {
    int threads = 256, blocks = (N + threads - 1) / threads;
    if (rounds == 0) { copy_kernel<<<blocks, threads>>>(input, out, N); return; }
    hash_round_kernel<<<blocks, threads>>>(input, out, N);
    for (int r = 1; r < rounds; ++r) hash_round_kernel<<<blocks, threads>>>(out, out, N);
}
