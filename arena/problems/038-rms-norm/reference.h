// CPU reference: RMS norm per row, the mean of squares accumulated in double precision.
inline void reference(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    for (int r = 0; r < M; ++r) {
        const float* x = input + (size_t)r * N;
        double ms = 0;
        for (int j = 0; j < N; ++j) ms += (double)x[j] * (double)x[j];
        ms /= N;
        double inv = 1.0 / std::sqrt(ms + (double)eps);
        for (int j = 0; j < N; ++j) output[(size_t)r * N + j] = (float)((double)x[j] * inv * (double)gamma[j]);
    }
}
