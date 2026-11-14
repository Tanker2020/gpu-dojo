// CPU reference: out[n][p][c] = in[n][c][p], p = h * W + w.
inline void reference(const float* in, float* out, int N, int C, int H, int W) {
    size_t HW = (size_t)H * W;
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c)
            for (size_t p = 0; p < HW; ++p)
                out[((size_t)n * HW + p) * C + c] = in[((size_t)n * C + c) * HW + p];
}
