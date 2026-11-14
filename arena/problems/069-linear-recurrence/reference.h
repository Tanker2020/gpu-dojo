// CPU reference: h[t] = a[t] * h[t-1] + b[t], h[-1] = 0, evaluated sequentially in double.
inline void reference(const float* a, const float* b, float* h, int N) {
    double prev = 0.0;
    for (int t = 0; t < N; ++t) {
        prev = (double)a[t] * prev + (double)b[t];
        h[t] = (float)prev;
    }
}
