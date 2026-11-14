#include <cuda_runtime.h>

// Naive: one thread per output ELEMENT. Each thread recomputes the frequency (powf) and the sine/cosine of its pair,
// so every pair is processed twice, once from each half, and the same angle is recomputed for every head.
__global__ void rope_element(const float* x, const int* pos, float* out, int S, int NH, int D, float base) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)S * NH * D;
    if (idx >= total) return;
    int half = D / 2;
    int d = (int)(idx % D);
    size_t row = idx / D;                       // token * NH + head
    int s = (int)(row / NH);
    int i = d < half ? d : d - half;
    float theta = (float)pos[s] * powf(base, -2.0f * i / D);
    float c, sn;
    sincosf(theta, &sn, &c);
    float a = x[row * D + i], b = x[row * D + i + half];
    out[idx] = d < half ? a * c - b * sn : b * c + a * sn;
}

void solve(const float* x, const int* pos, float* out, int S, int NH, int D, float base) {
    size_t total = (size_t)S * NH * D;
    rope_element<<<(unsigned)((total + 255) / 256), 256>>>(x, pos, out, S, NH, D, base);
}
