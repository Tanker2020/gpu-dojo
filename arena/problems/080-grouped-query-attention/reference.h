// CPU reference: grouped-query attention with a causal mask aligned to the END of the key sequence.
// Q, output: [B][Hq][Sq][d]; K, V: [B][Hkv][Skv][d].  Query head h uses key/value head h / (Hq / Hkv).
// Query i sits at absolute position Skv - Sq + i and sees keys 0 .. Skv - Sq + i.
inline void reference(const float* Q, const float* K, const float* V, float* output,
                      int B, int Hq, int Hkv, int Sq, int Skv, int d) {
    std::vector<double> s(Skv), o(d);
    double scale = 1.0 / std::sqrt((double)d);
    int g = Hq / Hkv;
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < Hq; ++h) {
            size_t qb = ((size_t)b * Hq + h) * Sq * d;
            size_t kb = ((size_t)b * Hkv + h / g) * Skv * d;
            for (int i = 0; i < Sq; ++i) {
                int n = Skv - Sq + i + 1;
                double mx = -1e300;
                for (int j = 0; j < n; ++j) {
                    double dot = 0;
                    for (int k = 0; k < d; ++k) dot += (double)Q[qb + (size_t)i * d + k] * (double)K[kb + (size_t)j * d + k];
                    s[j] = dot * scale;
                    mx = std::max(mx, s[j]);
                }
                double z = 0;
                for (int j = 0; j < n; ++j) { s[j] = std::exp(s[j] - mx); z += s[j]; }
                std::fill(o.begin(), o.end(), 0.0);
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < d; ++k) o[k] += s[j] * (double)V[kb + (size_t)j * d + k];
                for (int k = 0; k < d; ++k) output[qb + (size_t)i * d + k] = (float)(o[k] / z);
            }
        }
}
