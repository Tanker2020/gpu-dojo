#include <cuda_runtime.h>
#include <cstdint>

__global__ void transform(uint32_t* data, long long n, int rounds) {
    // TODO: for each element apply `rounds` times: x ^= x >> 16; x *= 0x45d9f3b; x ^= x >> 13; x += 0x9e3779b9;
}

// h_in, h_out: HOST pointers to PINNED memory, n uint32 each (so cudaMemcpyAsync can overlap with kernels).
// Keep device memory small: you do not need the whole array on the GPU at once.
void solve(const uint32_t* h_in, uint32_t* h_out, long long n, int rounds) {
    // TODO: chunk the data across several streams so that upload, compute and download overlap
}
