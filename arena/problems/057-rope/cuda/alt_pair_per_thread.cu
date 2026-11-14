#include <cuda_runtime.h>

// One thread per PAIR (two elements): half the threads and half the trigonometry of the per-element kernel, but the
// cosine and sine are still recomputed for every head of the token.
__global__ void rope_pair(const float* __restrict__ x, const int* __restrict__ pos, float* __restrict__ out,
                          size_t pairs, int NH, int D, float base) {
    size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    int half = D / 2;
    int i = (int)(p % half);
    size_t row = p / half;                       // token * NH + head
    int s = (int)(row / NH);
    float theta = (float)pos[s] * powf(base, -2.0f * i / D);
    float c, sn;
    sincosf(theta, &sn, &c);
    float a = x[row * D + i], b = x[row * D + i + half];
    out[row * D + i] = a * c - b * sn;
    out[row * D + i + half] = b * c + a * sn;
}

void solve(const float* x, const int* pos, float* out, int S, int NH, int D, float base) {
    size_t pairs = (size_t)S * NH * (D / 2);
    rope_pair<<<(unsigned)((pairs + 255) / 256), 256>>>(x, pos, out, pairs, NH, D, base);
}
