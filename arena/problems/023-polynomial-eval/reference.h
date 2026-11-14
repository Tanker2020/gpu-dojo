// CPU reference: Horner's rule in double precision.
inline void reference(const float* coeffs, const float* x, float* out, int D, int N) {
    for (int i = 0; i < N; ++i) {
        double r = 0.0, xv = x[i];
        for (int k = D - 1; k >= 0; --k) r = r * xv + coeffs[k];
        out[i] = (float)r;
    }
}
