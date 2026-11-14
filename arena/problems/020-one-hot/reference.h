// CPU reference: out (N x C, row-major) = one-hot of labels.
inline void reference(const int* labels, float* out, int N, int C) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < C; ++j) out[(size_t)i * C + j] = (j == labels[i]) ? 1.0f : 0.0f;
}
