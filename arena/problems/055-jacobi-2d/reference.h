// CPU reference: T Jacobi iterations in double, fixed border.
inline void reference(const float* in, float* out, int H, int W, int T) {
    std::vector<double> a(in, in + (size_t)H * W), b(a);
    for (int t = 0; t < T; ++t) {
        for (int y = 1; y + 1 < H; ++y)
            for (int x = 1; x + 1 < W; ++x)
                b[(size_t)y * W + x] = 0.25 * (a[(size_t)(y - 1) * W + x] + a[(size_t)(y + 1) * W + x] + a[(size_t)y * W + x - 1] + a[(size_t)y * W + x + 1]);
        std::swap(a, b);
    }
    for (size_t i = 0; i < (size_t)H * W; ++i) out[i] = (float)a[i];
}
