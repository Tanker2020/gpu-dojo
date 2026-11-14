// CPU reference: causal self-attention, all arithmetic in double.
// Query i attends to keys 0..i (the key at the query's own position included).
inline void reference(const float* Q, const float* K, const float* V, float* output, int S, int d) {
    std::vector<double> s(S), o(d);
    double scale = 1.0 / std::sqrt((double)d);
    for (int i = 0; i < S; ++i) {
        double mx = -1e300;
        for (int j = 0; j <= i; ++j) {
            double dot = 0;
            for (int k = 0; k < d; ++k) dot += (double)Q[(size_t)i * d + k] * (double)K[(size_t)j * d + k];
            s[j] = dot * scale;
            mx = std::max(mx, s[j]);
        }
        double z = 0;
        for (int j = 0; j <= i; ++j) { s[j] = std::exp(s[j] - mx); z += s[j]; }
        std::fill(o.begin(), o.end(), 0.0);
        for (int j = 0; j <= i; ++j)
            for (int k = 0; k < d; ++k) o[k] += s[j] * (double)V[(size_t)j * d + k];
        for (int k = 0; k < d; ++k) output[(size_t)i * d + k] = (float)(o[k] / z);
    }
}
