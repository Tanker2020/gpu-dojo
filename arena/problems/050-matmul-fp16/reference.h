// CPU reference: float inputs widened to double, double accumulation, one rounding to half at the end.
inline void reference(const __half* A, const __half* B, __half* C, int M, int N, int K) {
    std::vector<float> a((size_t)M * K), b((size_t)K * N);
    for (size_t i = 0; i < a.size(); ++i) a[i] = __half2float(A[i]);
    for (size_t i = 0; i < b.size(); ++i) b[i] = __half2float(B[i]);
    std::vector<double> row(N);
    for (int i = 0; i < M; ++i) {
        std::fill(row.begin(), row.end(), 0.0);
        for (int k = 0; k < K; ++k) {
            double x = a[(size_t)i * K + k];
            const float* br = &b[(size_t)k * N];
            for (int j = 0; j < N; ++j) row[j] += x * (double)br[j];
        }
        for (int j = 0; j < N; ++j) C[(size_t)i * N + j] = __float2half((float)row[j]);
    }
}
