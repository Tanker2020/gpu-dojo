// CPU reference: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
inline void reference(const float* x, float* out, int N) {
    for (int i = 0; i < N; ++i) {
        double v = x[i];
        double u = 0.7978845608028654 * (v + 0.044715 * v * v * v);
        out[i] = (float)(0.5 * v * (1.0 + std::tanh(u)));
    }
}
