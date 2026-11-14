// CPU reference: out[i] = max(x[i], 0)
inline void reference(const float* x, float* out, int N) {
    for (int i = 0; i < N; ++i) {
        double v = x[i];
        out[i] = (float)(v > 0 ? v : 0.0);
    }
}
