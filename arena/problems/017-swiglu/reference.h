// CPU reference: out[i] = silu(a[i]) * b[i], a = input[0..N), b = input[N..2N)
inline void reference(const float* input, float* out, int N) {
    for (int i = 0; i < N; ++i) {
        double a = input[i], b = input[N + i];
        out[i] = (float)(a / (1.0 + std::exp(-a)) * b);
    }
}
