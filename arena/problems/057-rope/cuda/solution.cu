#include <cuda_runtime.h>

// One block per token. The first D/2 threads compute the cosine/sine table of the token ONCE (the angle does not
// depend on the head) into shared memory; then all threads loop over the NH * D/2 pairs of the token, each pair
// being two coalesced loads, a table lookup, and two coalesced stores.
#define MAXHALF 128

__global__ void rope_token(const float* __restrict__ x, const int* __restrict__ pos, float* __restrict__ out,
                           int NH, int D, float log2base) {
    __shared__ float s_cos[MAXHALF], s_sin[MAXHALF];
    int half = D / 2;
    size_t s = blockIdx.x;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float freq = exp2f(-2.0f * i / D * log2base);          // base^(-2i/D)
        float c, sn;
        sincosf((float)pos[s] * freq, &sn, &c);
        s_cos[i] = c; s_sin[i] = sn;
    }
    __syncthreads();
    const float* xin = x + s * NH * D;
    float* xout = out + s * NH * D;
    for (int p = threadIdx.x; p < NH * half; p += blockDim.x) {
        int h = p / half, i = p - h * half;
        float a = xin[h * D + i], b = xin[h * D + i + half];
        float c = s_cos[i], sn = s_sin[i];
        xout[h * D + i] = a * c - b * sn;
        xout[h * D + i + half] = b * c + a * sn;
    }
}

void solve(const float* x, const int* pos, float* out, int S, int NH, int D, float base) {
    int threads = min(256, max(32, ((NH * (D / 2) + 31) / 32) * 32));
    rope_token<<<S, threads>>>(x, pos, out, NH, D, log2f(base));
}
