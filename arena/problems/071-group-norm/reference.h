// CPU reference: group normalization over (C/G channels) x S contiguous elements of each (sample, group), in double.
inline void reference(const float* x, const float* gamma, const float* beta, float* y, int N, int C, int S, int G, float eps) {
    int Cg = C / G;
    size_t gs = (size_t)Cg * S;
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < G; ++g) {
            const float* xp = x + ((size_t)n * C + (size_t)g * Cg) * S;
            float* yp = y + ((size_t)n * C + (size_t)g * Cg) * S;
            double mean = 0.0;
            for (size_t i = 0; i < gs; ++i) mean += xp[i];
            mean /= (double)gs;
            double var = 0.0;
            for (size_t i = 0; i < gs; ++i) { double d = xp[i] - mean; var += d * d; }
            var /= (double)gs;
            double rstd = 1.0 / std::sqrt(var + (double)eps);
            for (size_t i = 0; i < gs; ++i) {
                int c = g * Cg + (int)(i / S);
                yp[i] = (float)((xp[i] - mean) * rstd * gamma[c] + beta[c]);
            }
        }
}
