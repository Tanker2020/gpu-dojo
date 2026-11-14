// CPU reference: the dot product of two float vectors, accumulated in double.
inline void reference(const float* A, const float* B, float* output, int N) {
    double s = 0;
    for (int i = 0; i < N; ++i) s += (double)A[i] * (double)B[i];
    output[0] = (float)s;
}

// Custom checker: the allowed error scales with the sum of the magnitudes of the products, because the
// order in which a GPU adds them is not fixed. |got - exact| <= 1e-5 * sum|A*B| + 1e-6.
inline bool check_output(const Case& c, std::string& msg) {
    double s_abs = 0, exact = 0;
    for (int i = 0; i < c.N; ++i) {
        double p = (double)c.A[i] * (double)c.B[i];
        exact += p;
        s_abs += std::fabs(p);
    }
    double got = c.output_got[0];
    double tol = 1e-5 * s_abs + 1e-6;
    if (std::isfinite(got) && std::fabs(got - exact) <= tol) return true;
    char b[220];
    snprintf(b, sizeof b, "dot product is %.9g but the exact value is %.9g (|error| %.4g > allowed %.4g = 1e-5*sum|A*B| + 1e-6)",
             got, exact, std::fabs(got - exact), tol);
    msg = b;
    return false;
}
