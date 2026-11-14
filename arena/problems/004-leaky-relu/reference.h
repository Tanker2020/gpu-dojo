// CPU reference: out[i] = x[i] if x[i] > 0 else alpha * x[i]
inline void reference(const float* x, float* out, float alpha, int N) {
    for (int i = 0; i < N; ++i) {
        double v = x[i];
        out[i] = (float)(v > 0 ? v : (double)alpha * v);
    }
}
