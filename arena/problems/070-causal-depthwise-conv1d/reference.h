// CPU reference: causal depthwise 1-D convolution, y[b][c][t] = bias[c] + sum_j w[c][j] * x[b][c][t - (K-1) + j] (x = 0 for t < 0).
inline void reference(const float* x, const float* w, const float* bias, float* y, int batch, int C, int L, int K) {
    for (int b = 0; b < batch; ++b)
        for (int c = 0; c < C; ++c) {
            const float* xr = x + ((size_t)b * C + c) * L;
            float* yr = y + ((size_t)b * C + c) * L;
            for (int t = 0; t < L; ++t) {
                double s = bias[c];
                for (int j = 0; j < K; ++j) {
                    int src = t - (K - 1) + j;
                    if (src >= 0) s += (double)w[(size_t)c * K + j] * (double)xr[src];
                }
                yr[t] = (float)s;
            }
        }
}
