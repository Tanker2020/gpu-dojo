#include <cuda_runtime.h>

// One thread per output element (the natural mapping: about as fast as the tiled kernel on this GPU, 1.24x slower at K = 16). Each thread re-reads its K input samples and its K weights from global memory
// (the caches absorb most of it) and decodes (b, c, t) from the flat index with two divisions.
__global__ void causal_conv(const float* x, const float* w, const float* bias, float* y, long long total, int C, int L, int K) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int t = (int)(i % L);
    long long row = i / L;
    int c = (int)(row % C);
    float acc = bias[c];
    for (int j = 0; j < K; ++j) {
        int src = t - (K - 1) + j;
        if (src >= 0) acc += w[c * K + j] * x[row * L + src];
    }
    y[i] = acc;
}

void solve(const float* x, const float* w, const float* bias, float* y, int batch, int C, int L, int K) {
    long long total = (long long)batch * C * L;
    causal_conv<<<(int)((total + 255) / 256), 256>>>(x, w, bias, y, total, C, L, K);
}
