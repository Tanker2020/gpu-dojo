// CPU reference: double accumulation, one matrix after the other.
inline void reference(const float* A, const float* B, float* C, int batch, int M, int N, int K) {
    std::vector<double> row(N);
    for (int b = 0; b < batch; ++b) {
        const float* a = A + (size_t)b * M * K;
        const float* bb = B + (size_t)b * K * N;
        float* c = C + (size_t)b * M * N;
        for (int i = 0; i < M; ++i) {
            std::fill(row.begin(), row.end(), 0.0);
            for (int k = 0; k < K; ++k) {
                double x = a[(size_t)i * K + k];
                for (int j = 0; j < N; ++j) row[j] += x * (double)bb[(size_t)k * N + j];
            }
            for (int j = 0; j < N; ++j) c[(size_t)i * N + j] = (float)row[j];
        }
    }
}
