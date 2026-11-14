// CPU reference: y = A x in double precision.
inline void reference(const float* A, const float* x, float* y, int M, int N) {
    for (int i = 0; i < M; ++i) {
        double s = 0.0;
        for (int j = 0; j < N; ++j) s += (double)A[(size_t)i * N + j] * x[j];
        y[i] = (float)s;
    }
}
