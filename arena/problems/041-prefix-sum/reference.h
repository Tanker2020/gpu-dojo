// CPU reference: the inclusive prefix sum accumulated in double precision.
inline void reference(const float* input, float* output, int N) {
    double s = 0;
    for (int i = 0; i < N; ++i) { s += input[i]; output[i] = (float)s; }
}

// Custom checker: |got[i] - P[i]| <= 1e-5 * (|x[0]| + ... + |x[i]|) + 1e-4, with P the exact prefix sum.
// The allowed error grows with the magnitude of what was added so far, so any summation tree passes.
inline bool check_output(const Case& c, std::string& msg) {
    double p = 0, pabs = 0;
    for (int i = 0; i < c.N; ++i) {
        p += (double)c.input[i];
        pabs += std::fabs((double)c.input[i]);
        double got = c.output_got[i];
        double tol = 1e-5 * pabs + 1e-4;
        if (!std::isfinite(got) || std::fabs(got - p) > tol) {
            char b[240];
            snprintf(b, sizeof b, "output[%d] is %.9g but the exact prefix sum is %.9g (|error| %.4g > allowed %.4g = 1e-5*sum|x| + 1e-4)",
                     i, got, p, std::fabs(got - p), tol);
            msg = b;
            return false;
        }
    }
    return true;
}
