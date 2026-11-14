// CPU reference: per-column mean and biased variance in double precision, then the affine normalization.
inline void reference(const float* input, const float* gamma, const float* beta, float* output, int N, int C, float eps) {
    std::vector<double> mean(C, 0.0), var(C, 0.0);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) mean[c] += input[(size_t)n * C + c];
    for (int c = 0; c < C; ++c) mean[c] /= N;
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) {
            double d = (double)input[(size_t)n * C + c] - mean[c];
            var[c] += d * d;
        }
    for (int c = 0; c < C; ++c) var[c] /= N;
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c)
            output[(size_t)n * C + c] = (float)(((double)input[(size_t)n * C + c] - mean[c]) / std::sqrt(var[c] + (double)eps) * gamma[c] + beta[c]);
}
