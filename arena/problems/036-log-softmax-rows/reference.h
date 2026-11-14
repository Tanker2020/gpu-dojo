// CPU reference: log-softmax per row via log-sum-exp, in double precision.
inline void reference(const float* input, float* output, int M, int N) {
    for (int r = 0; r < M; ++r) {
        const float* x = input + (size_t)r * N;
        double m = x[0];
        for (int j = 1; j < N; ++j) m = std::max(m, (double)x[j]);
        double s = 0;
        for (int j = 0; j < N; ++j) s += std::exp((double)x[j] - m);
        double lse = m + std::log(s);
        for (int j = 0; j < N; ++j) output[(size_t)r * N + j] = (float)((double)x[j] - lse);
    }
}
