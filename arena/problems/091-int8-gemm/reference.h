// CPU reference: exact integer arithmetic (64-bit accumulation; the true sums fit in an int32 for K <= 8192).
inline void reference(const int8_t* A, const int8_t* B, int* C, int M, int N, int K) {
    std::vector<long long> row(N);
    for (int i = 0; i < M; ++i) {
        std::fill(row.begin(), row.end(), 0LL);
        for (int k = 0; k < K; ++k) {
            long long a = A[(size_t)i * K + k];
            if (a == 0) continue;
            const int8_t* b = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) row[j] += a * (long long)b[j];
        }
        for (int j = 0; j < N; ++j) C[(size_t)i * N + j] = (int)row[j];
    }
}
// Custom generator: a mixture of the extreme values -128 and 127 (and 0, 1, -1): the sums that hurt int16 intermediates and unsigned reinterpretation.
inline void gen_extremes(Case& c, std::mt19937& rng) {
    const int8_t pool[8] = {-128, -128, -128, 127, -1, 1, 0, -128};
    c.A.resize((size_t)c.M * c.K);
    c.B.resize((size_t)c.K * c.N);
    for (auto& x : c.A) x = pool[rng() & 7];
    for (auto& x : c.B) x = pool[rng() & 7];
}
