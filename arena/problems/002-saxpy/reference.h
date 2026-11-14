// CPU reference: out[i] = a * x[i] + y[i]
inline void reference(const float* x, const float* y, float* out, float a, int N) {
    for (int i = 0; i < N; ++i) out[i] = (float)((double)a * x[i] + y[i]);
}
