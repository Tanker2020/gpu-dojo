// CPU reference: out (M x N, row-major) = u v^T
inline void reference(const float* u, const float* v, float* out, int M, int N) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) out[(size_t)i * N + j] = u[i] * v[j];
}
