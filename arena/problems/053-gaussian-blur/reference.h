// CPU reference: horizontal pass, then vertical pass, in double precision (equal to the 2D formula because the
// clamp acts on each coordinate separately). Verified against the hand-computed examples.
inline void reference(const float* image, const float* weights, float* out, int H, int W, int R) {
    std::vector<double> tmp((size_t)H * W);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double s = 0;
            for (int d = -R; d <= R; ++d) {
                int xx = std::min(std::max(x + d, 0), W - 1);
                s += (double)weights[d + R] * (double)image[(size_t)y * W + xx];
            }
            tmp[(size_t)y * W + x] = s;
        }
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double s = 0;
            for (int d = -R; d <= R; ++d) {
                int yy = std::min(std::max(y + d, 0), H - 1);
                s += (double)weights[d + R] * tmp[(size_t)yy * W + x];
            }
            out[(size_t)y * W + x] = (float)s;
        }
}

// Custom generator: a normalised Gaussian with sigma = R / 2 (sigma = 0.5 for R = 0 -> weights = [1]); fills `weights`.
inline void gen_gaussian_w(Case& c, std::mt19937&) {
    int R = c.R;
    double sigma = R > 0 ? R / 2.0 : 0.5, sum = 0;
    std::vector<double> w(2 * R + 1);
    for (int d = -R; d <= R; ++d) { w[d + R] = std::exp(-0.5 * d * d / (sigma * sigma)); sum += w[d + R]; }
    c.weights.resize(2 * R + 1);
    for (int i = 0; i < 2 * R + 1; ++i) c.weights[i] = (float)(w[i] / sum);
}
