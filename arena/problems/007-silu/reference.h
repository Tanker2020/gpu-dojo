// CPU reference: x[i] * sigmoid(x[i])
inline void reference(const float* x, float* out, int N) {
    for (int i = 0; i < N; ++i) {
        double v = x[i];
        out[i] = (float)(v / (1.0 + std::exp(-v)));
    }
}
