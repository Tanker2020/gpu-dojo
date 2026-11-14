// CPU reference: multi-head attention with a per-sequence key length, all arithmetic in double.
// Layout: Q, K, V, output are [B][H][S][d]; sequence b uses only keys 0 .. lens[b]-1.
inline void reference(const float* Q, const float* K, const float* V, const int* lens, float* output,
                      int B, int H, int S, int d) {
    std::vector<double> s(S), o(d);
    double scale = 1.0 / std::sqrt((double)d);
    for (int b = 0; b < B; ++b) {
        int n = lens[b];
        for (int h = 0; h < H; ++h) {
            size_t base = ((size_t)b * H + h) * S * d;
            for (int i = 0; i < S; ++i) {
                double mx = -1e300;
                for (int j = 0; j < n; ++j) {
                    double dot = 0;
                    for (int k = 0; k < d; ++k) dot += (double)Q[base + (size_t)i * d + k] * (double)K[base + (size_t)j * d + k];
                    s[j] = dot * scale;
                    mx = std::max(mx, s[j]);
                }
                double z = 0;
                for (int j = 0; j < n; ++j) { s[j] = std::exp(s[j] - mx); z += s[j]; }
                std::fill(o.begin(), o.end(), 0.0);
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < d; ++k) o[k] += s[j] * (double)V[base + (size_t)j * d + k];
                for (int k = 0; k < d; ++k) output[base + (size_t)i * d + k] = (float)(o[k] / z);
            }
        }
    }
}
