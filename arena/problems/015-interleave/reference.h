// CPU reference: out[2i] = a[i], out[2i + 1] = b[i]
inline void reference(const float* a, const float* b, float* out, int N) {
    for (int i = 0; i < N; ++i) { out[2 * (long long)i] = a[i]; out[2 * (long long)i + 1] = b[i]; }
}
