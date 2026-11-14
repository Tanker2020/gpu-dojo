#include <cuda_runtime.h>

__device__ __forceinline__ unsigned int fnv_round(unsigned int v) {
    unsigned int h = 2166136261u;
    h = (h ^ (v & 0xFFu)) * 16777619u;
    h = (h ^ ((v >> 8) & 0xFFu)) * 16777619u;
    h = (h ^ ((v >> 16) & 0xFFu)) * 16777619u;
    h = (h ^ (v >> 24)) * 16777619u;
    return h;
}

// One thread per element: one load, `rounds` rounds in a register, one store.
__global__ void hash_chain_kernel(const unsigned int* input, unsigned int* out, int rounds, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        unsigned int v = input[i];
        for (int r = 0; r < rounds; ++r) v = fnv_round(v);
        out[i] = v;
    }
}

void solve(const unsigned int* input, unsigned int* out, int rounds, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    hash_chain_kernel<<<blocks, threads>>>(input, out, rounds, N);
}
