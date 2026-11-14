// CPU reference: double accumulation. beta == 0 means C is not read.
inline void reference(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    std::vector<double> row(N);
    for (int i = 0; i < M; ++i) {
        std::fill(row.begin(), row.end(), 0.0);
        for (int k = 0; k < K; ++k) {
            double a = A[(size_t)i * K + k];
            const float* b = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) row[j] += a * (double)b[j];
        }
        for (int j = 0; j < N; ++j) {
            double old = (beta == 0.0f) ? 0.0 : (double)beta * (double)C[(size_t)i * N + j];
            C[(size_t)i * N + j] = (float)((double)alpha * row[j] + old);
        }
    }
}

// Custom generator: C filled with NaN (it is an input too).
inline void gen_nan_fill(Case& c, std::mt19937&) { c.C.assign((size_t)c.M * c.N, std::nanf("")); }
