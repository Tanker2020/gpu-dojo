// CPU reference: the sum of N floats, accumulated in double.
inline void reference(const float* input, float* output, int N) {
    double s = 0;
    for (int i = 0; i < N; ++i) s += input[i];
    output[0] = (float)s;
}

// Custom checker: the allowed error scales with the sum of magnitudes, because the order in which a
// GPU adds the numbers is not fixed. |got - exact| <= 1e-5 * sum|x| + 1e-6.
inline bool check_output(const Case& c, std::string& msg) {
    double s_abs = 0;
    for (float x : c.input) s_abs += std::fabs((double)x);
    double exact = 0;
    for (float x : c.input) exact += (double)x;
    double got = c.output_got[0];
    double tol = 1e-5 * s_abs + 1e-6;
    if (std::isfinite(got) && std::fabs(got - exact) <= tol) return true;
    char b[200];
    snprintf(b, sizeof b, "sum is %.9g but the exact sum is %.9g (|error| %.4g > allowed %.4g = 1e-5*sum|x| + 1e-6)",
             got, exact, std::fabs(got - exact), tol);
    msg = b;
    return false;
}
