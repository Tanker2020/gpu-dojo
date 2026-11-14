// CPU reference: layer norm per row, mean and (biased) variance in double precision.
inline void reference(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    for (int r = 0; r < M; ++r) {
        const float* x = input + (size_t)r * N;
        double mean = 0;
        for (int j = 0; j < N; ++j) mean += x[j];
        mean /= N;
        double var = 0;
        for (int j = 0; j < N; ++j) var += ((double)x[j] - mean) * ((double)x[j] - mean);
        var /= N;
        double inv = 1.0 / std::sqrt(var + (double)eps);
        for (int j = 0; j < N; ++j) output[(size_t)r * N + j] = (float)(((double)x[j] - mean) * inv * gamma[j] + beta[j]);
    }
}
