// CPU reference: 1 / (1 + exp(-x[i]))
inline void reference(const float* x, float* out, int N) {
    for (int i = 0; i < N; ++i) {
        double v = x[i];
        out[i] = (float)(1.0 / (1.0 + std::exp(-v)));
    }
}
