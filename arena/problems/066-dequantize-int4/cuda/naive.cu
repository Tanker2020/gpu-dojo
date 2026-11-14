#include <cuda_runtime.h>
#include <cstdint>

// Naive: one thread per scale GROUP. The thread looks up its scale once and walks the G elements of its group serially.
// Natural (the scale is loaded once), but neighbouring threads write addresses G floats apart, so no warp store is
// coalesced, and with a group of 128 only N/128 threads exist.
__global__ void dequant_group(const uint8_t* packed, const float* scales, float* out, int N, int G) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    long long lo = (long long)g * G;
    if (lo >= N) return;
    long long hi = lo + G < N ? lo + G : N;
    float s = scales[g];
    for (long long i = lo; i < hi; ++i) {
        int byte = packed[i >> 1];
        int q = (i & 1) ? (byte >> 4) : (byte & 15);
        out[i] = (float)(q - 8) * s;
    }
}

void solve(const uint8_t* packed, const float* scales, float* out, int N, int G) {
    int groups = (int)(((long long)N + G - 1) / G);
    dequant_group<<<(groups + 127) / 128, 128>>>(packed, scales, out, N, G);
}
