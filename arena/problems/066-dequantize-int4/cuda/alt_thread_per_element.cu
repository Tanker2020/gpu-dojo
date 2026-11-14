#include <cuda_runtime.h>
#include <cstdint>

// One thread per output element (about as fast as the solution on this GPU). Every packed byte is read by two threads, every scale by up to G threads,
// and the stores are one float per thread.
__global__ void dequant(const uint8_t* packed, const float* scales, float* out, int N, int G) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int byte = packed[i >> 1];
    int q = (i & 1) ? (byte >> 4) : (byte & 15);
    out[i] = (float)(q - 8) * scales[i / G];
}

void solve(const uint8_t* packed, const float* scales, float* out, int N, int G) {
    dequant<<<(N + 255) / 256, 256>>>(packed, scales, out, N, G);
}
