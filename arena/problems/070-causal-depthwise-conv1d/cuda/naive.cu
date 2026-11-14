#include <cuda_runtime.h>

// Naive: one thread per (batch, channel) row, "the channels are independent, so give each one a thread". The thread walks
// its row of L samples serially and re-reads K taps for every output. Correct, but consecutive threads read addresses L
// floats apart (nothing is coalesced) and only batch * C threads exist.
__global__ void causal_conv(const float* x, const float* w, const float* bias, float* y, int rows, int C, int L, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int c = row % C;
    const float* xr = x + (size_t)row * L;
    float* yr = y + (size_t)row * L;
    for (int t = 0; t < L; ++t) {
        float acc = bias[c];
        for (int j = 0; j < K; ++j) {
            int src = t - (K - 1) + j;
            if (src >= 0) acc += w[c * K + j] * xr[src];
        }
        yr[t] = acc;
    }
}

void solve(const float* x, const float* w, const float* bias, float* y, int batch, int C, int L, int K) {
    int rows = batch * C;
    causal_conv<<<(rows + 127) / 128, 128>>>(x, w, bias, y, rows, C, L, K);
}
