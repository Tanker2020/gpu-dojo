#include <cuda_runtime.h>
#include <cstdint>

// One thread decodes 8 consecutive elements = one aligned 32-bit word of `packed`, and writes them as two float4.
// The scale is looked up once when all 8 elements fall in one group (the usual case: G is a multiple of 8) and per
// element otherwise. The last, partial word (N not a multiple of 8) is handled element by element.
__global__ void dequant8(const uint8_t* __restrict__ packed, const float* __restrict__ scales, float* __restrict__ out, int N, int G) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long i0 = t * 8;
    if (i0 >= N) return;
    if (i0 + 8 <= N) {
        unsigned int w = reinterpret_cast<const unsigned int*>(packed)[t];
        int g0 = (int)(i0 / G), g1 = (int)((i0 + 7) / G);
        float v[8];
        if (g0 == g1) {
            float s = scales[g0];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = (float)((int)((w >> (4 * k)) & 15u) - 8) * s;
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = (float)((int)((w >> (4 * k)) & 15u) - 8) * scales[(int)((i0 + k) / G)];
        }
        float4* o = reinterpret_cast<float4*>(out + i0);
        o[0] = make_float4(v[0], v[1], v[2], v[3]);
        o[1] = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        for (long long i = i0; i < N; ++i) {
            int byte = packed[i >> 1];
            int q = (i & 1) ? (byte >> 4) : (byte & 15);
            out[i] = (float)(q - 8) * scales[(int)(i / G)];
        }
    }
}

void solve(const uint8_t* packed, const float* scales, float* out, int N, int G) {
    long long threads_needed = ((long long)N + 7) / 8;
    int blocks = (int)((threads_needed + 255) / 256);
    dequant8<<<blocks, 256>>>(packed, scales, out, N, G);
}
