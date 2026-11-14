// CPU reference: forward DFT  X[k] = sum_n x[n] * exp(-2*pi*i*n*k/N)  (no scaling) by an iterative radix-2 FFT with bit reversal,
// in double precision. input and output hold N complex numbers as interleaved (re, im) float pairs, 2N floats each.
inline void reference(const float* input, float* output, int N) {
    std::vector<double> re(N), im(N);
    int lg = 0;
    while ((1 << lg) < N) ++lg;
    for (int i = 0; i < N; ++i) {
        int r = 0;
        for (int b = 0; b < lg; ++b) if (i & (1 << b)) r |= 1 << (lg - 1 - b);
        re[r] = input[2 * (size_t)i];
        im[r] = input[2 * (size_t)i + 1];
    }
    std::vector<double> cw(std::max(1, N / 2)), sw(std::max(1, N / 2));
    for (int m = 0; m < N / 2; ++m) { cw[m] = std::cos(-2.0 * M_PI * m / N); sw[m] = std::sin(-2.0 * M_PI * m / N); }
    for (int h = 1; h < N; h <<= 1) {
        for (int s = 0; s < N; s += 2 * h) {
            for (int j = 0; j < h; ++j) {
                int idx = j * (N / (2 * h));
                double wr = cw[idx], wi = sw[idx];
                double br = re[s + j + h] * wr - im[s + j + h] * wi, bi = re[s + j + h] * wi + im[s + j + h] * wr;
                double ar = re[s + j], ai = im[s + j];
                re[s + j] = ar + br; im[s + j] = ai + bi;
                re[s + j + h] = ar - br; im[s + j + h] = ai - bi;
            }
        }
    }
    for (int i = 0; i < N; ++i) { output[2 * (size_t)i] = (float)re[i]; output[2 * (size_t)i + 1] = (float)im[i]; }
}

// Custom checker: the error is measured against the ENERGY of the expected spectrum, because the rounding error of a float FFT grows
// with the size of the signal, not with the size of any one output. The output passes if
//     sqrt(sum_k |got[k] - exp[k]|^2)  <=  2e-6 * sqrt(sum_k |exp[k]|^2)
// (a correct float FFT is around 2e-7 for N = 2^24; a wrong direction, a missing bit reversal or a bad twiddle is orders of magnitude off).
inline bool check_output(const Case& c, std::string& msg) {
    const size_t n2 = 2 * (size_t)c.N;
    double err = 0, ref = 0;
    size_t worst = 0;
    double worst_e = -1;
    for (size_t i = 0; i < n2; ++i) {
        double g = c.output_got[i], e = c.output_exp[i];
        if (!(std::fabs(g) <= 3.0e38)) { char b[160]; snprintf(b, sizeof b, "output[%zu] = %g is not finite", i, g); msg = b; return false; }
        double dlt = (g - e) * (g - e);
        err += dlt; ref += e * e;
        if (dlt > worst_e) { worst_e = dlt; worst = i; }
    }
    double rel = ref > 0 ? std::sqrt(err / ref) : std::sqrt(err);
    if (rel > 2e-6) {
        char b[260];
        snprintf(b, sizeof b, "relative L2 error %.3g exceeds 2e-6 (largest single error at output[%zu] = bin %zu %s: got %.7g, expected %.7g)",
                 rel, worst, worst / 2, (worst & 1) ? "imag" : "real", (double)c.output_got[worst], (double)c.output_exp[worst]);
        msg = b; return false;
    }
    return true;
}

// Custom generators (all fill `input`, 2N floats):
//   impulse  x[1] = 1 (x[0] = 1 when N = 1), everything else 0:  X[k] = exp(-2*pi*i*k/N) -- tells the transform direction
//   tone     x[n] = exp(+2*pi*i*3*n/N) (frequency 3 mod N): the spectrum is a single spike of height N at bin 3 (N >= 4), or
//            at bin (3 mod N) in general
inline void gen_impulse(Case& c, std::mt19937&) {
    c.input.assign(2 * (size_t)c.N, 0.f);
    c.input[c.N > 1 ? 2 : 0] = 1.f;
}
inline void gen_tone(Case& c, std::mt19937&) {
    c.input.resize(2 * (size_t)c.N);
    for (int n = 0; n < c.N; ++n) {
        long long ph = (3LL * n) % c.N;
        double a = 2.0 * M_PI * (double)ph / (double)c.N;
        c.input[2 * (size_t)n] = (float)std::cos(a);
        c.input[2 * (size_t)n + 1] = (float)std::sin(a);
    }
}
