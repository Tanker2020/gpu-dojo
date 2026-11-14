// CPU reference: causal sliding-window attention, double arithmetic.  Q, K, V, output are [H][S][d].
// Query i attends to the W most recent keys including itself: j in [max(0, i - W + 1), i].
inline void reference(const float* Q, const float* K, const float* V, float* output, int H, int S, int d, int W) {
    std::vector<double> s(S), o(d);
    double scale = 1.0 / std::sqrt((double)d);
    for (int h = 0; h < H; ++h) {
        size_t base = (size_t)h * S * d;
        for (int i = 0; i < S; ++i) {
            int lo = (int)std::max<long long>(0, (long long)i - W + 1);
            double mx = -1e300;
            for (int j = lo; j <= i; ++j) {
                double dot = 0;
                for (int k = 0; k < d; ++k) dot += (double)Q[base + (size_t)i * d + k] * (double)K[base + (size_t)j * d + k];
                s[j] = dot * scale;
                mx = std::max(mx, s[j]);
            }
            double z = 0;
            for (int j = lo; j <= i; ++j) { s[j] = std::exp(s[j] - mx); z += s[j]; }
            std::fill(o.begin(), o.end(), 0.0);
            for (int j = lo; j <= i; ++j)
                for (int k = 0; k < d; ++k) o[k] += s[j] * (double)V[base + (size_t)j * d + k];
            for (int k = 0; k < d; ++k) output[base + (size_t)i * d + k] = (float)(o[k] / z);
        }
    }
}
