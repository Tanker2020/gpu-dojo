#include <cuda_runtime.h>
#include <cstdint>

__global__ void transform(uint32_t* data, long long n, int rounds) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        uint32_t x = data[i];
        for (int r = 0; r < rounds; ++r) { x ^= x >> 16; x *= 0x45d9f3bu; x ^= x >> 13; x += 0x9e3779b9u; }
        data[i] = x;
    }
}

// Everything on the default stream: upload the whole buffer, transform it, download it. The three phases
// run strictly one after the other, so the copy engines idle while the kernel runs and vice versa.
void solve(const uint32_t* h_in, uint32_t* h_out, long long n, int rounds) {
    uint32_t* d = nullptr;
    size_t bytes = (size_t)n * sizeof(uint32_t);
    cudaMalloc(&d, bytes);
    cudaMemcpy(d, h_in, bytes, cudaMemcpyHostToDevice);
    transform<<<1024, 256>>>(d, n, rounds);
    cudaMemcpy(h_out, d, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d);
}
