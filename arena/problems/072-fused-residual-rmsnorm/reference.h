// CPU reference: sum = x + residual (float, like the GPU), out = sum * rsqrt(mean(sum^2) + eps) * weight, mean in double.
inline void reference(const float* x, const float* residual, const float* weight, float* sum_out, float* out, int M, int N, float eps) {
    for (int r = 0; r < M; ++r) {
        double ss = 0.0;
        for (int j = 0; j < N; ++j) {
            float s = x[(size_t)r * N + j] + residual[(size_t)r * N + j];
            sum_out[(size_t)r * N + j] = s;
            ss += (double)s * (double)s;
        }
        double f = 1.0 / std::sqrt(ss / N + (double)eps);
        for (int j = 0; j < N; ++j) out[(size_t)r * N + j] = (float)((double)sum_out[(size_t)r * N + j] * f * (double)weight[j]);
    }
}
