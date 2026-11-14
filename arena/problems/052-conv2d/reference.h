// CPU reference: valid cross-correlation, double accumulation.
inline void reference(const float* image, const float* kern, float* out, int H, int W, int KH, int KW) {
    int OH = H - KH + 1, OW = W - KW + 1;
    for (int i = 0; i < OH; ++i)
        for (int j = 0; j < OW; ++j) {
            double s = 0;
            for (int u = 0; u < KH; ++u)
                for (int v = 0; v < KW; ++v) s += (double)image[(size_t)(i + u) * W + j + v] * (double)kern[u * KW + v];
            out[(size_t)i * OW + j] = (float)s;
        }
}
