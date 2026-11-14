// CPU reference: clamp x[i] into [lo, hi]
inline void reference(const float* x, float* out, float lo, float hi, int N) {
    for (int i = 0; i < N; ++i) {
        double v = x[i];
        out[i] = (float)(v < lo ? lo : (v > hi ? hi : v));
    }
}
