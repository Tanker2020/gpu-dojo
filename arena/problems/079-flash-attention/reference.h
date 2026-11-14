// CPU reference: flash-attention forward for d = 64.  output = softmax(Q K^T / 8) V over the visible keys
// (all keys, or only j <= i when causal != 0) and lse = natural log of the softmax denominator sum exp(s).
inline void reference(const float* Q, const float* K, const float* V, float* output, float* lse, int S, int causal) {
    const int d = 64;
    std::vector<double> s(S), o(d);
    for (int i = 0; i < S; ++i) {
        int n = causal ? i + 1 : S;
        double mx = -1e300;
        for (int j = 0; j < n; ++j) {
            double dot = 0;
            for (int k = 0; k < d; ++k) dot += (double)Q[(size_t)i * d + k] * (double)K[(size_t)j * d + k];
            s[j] = dot / 8.0;
            mx = std::max(mx, s[j]);
        }
        double z = 0;
        for (int j = 0; j < n; ++j) { s[j] = std::exp(s[j] - mx); z += s[j]; }
        std::fill(o.begin(), o.end(), 0.0);
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < d; ++k) o[k] += s[j] * (double)V[(size_t)j * d + k];
        for (int k = 0; k < d; ++k) output[(size_t)i * d + k] = (float)(o[k] / z);
        lse[i] = (float)(mx + std::log(z));
    }
}
