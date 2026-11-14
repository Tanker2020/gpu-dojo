// CPU reference: out[i] = gelu_tanh(a[i]) * b[i], a = input[0..N), b = input[N..2N)
inline void reference(const float* input, float* out, int N) {
    for (int i = 0; i < N; ++i) {
        double a = input[i], b = input[N + i];
        double u = 0.7978845608028654 * (a + 0.044715 * a * a * a);
        out[i] = (float)(0.5 * a * (1.0 + std::tanh(u)) * b);
    }
}
