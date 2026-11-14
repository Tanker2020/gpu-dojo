// CPU reference: the mean over rows of logsumexp(row) - row[label], accumulated in double.
inline void reference(const float* logits, const int* labels, float* out, int N, int C) {
    double total = 0;
    for (int i = 0; i < N; ++i) {
        const float* x = logits + (size_t)i * C;
        double m = x[0];
        for (int j = 1; j < C; ++j) m = std::max(m, (double)x[j]);
        double s = 0;
        for (int j = 0; j < C; ++j) s += std::exp((double)x[j] - m);
        total += m + std::log(s) - (double)x[labels[i]];
    }
    out[0] = (float)(total / N);
}
