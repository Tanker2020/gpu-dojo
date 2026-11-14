// CPU reference: per-row absmax int8 quantization (symmetric, scale = absmax / 127, round half to even).
inline void reference(const float* X, int8_t* Q, float* scale, int M, int N) {
    for (int r = 0; r < M; ++r) {
        const float* x = X + (size_t)r * N;
        float amax = 0.0f;
        for (int j = 0; j < N; ++j) amax = std::max(amax, std::fabs(x[j]));
        float s = amax / 127.0f;
        scale[r] = s;
        for (int j = 0; j < N; ++j) {
            float q = (s == 0.0f) ? 0.0f : std::nearbyint(x[j] / s);
            Q[(size_t)r * N + j] = (int8_t)std::max(-127.0f, std::min(127.0f, q));
        }
    }
}

// Custom checker for Q: round half to even, but a solution that multiplies by 127/absmax instead of dividing by the
// scale may land on the other side of a value that is within a few float ulps of a .5 boundary. So: the integer must
// be within 0.5 (+ a float-rounding slack) of x / scale, and where x / scale is EXACTLY a half integer in double
// arithmetic, it must be the even neighbour (the reference value).
inline bool check_Q(const Case& c, std::string& msg) {
    for (int r = 0; r < c.M; ++r) {
        double s = c.scale_exp[r];
        for (int j = 0; j < c.N; ++j) {
            size_t i = (size_t)r * c.N + j;
            int got = c.Q_got[i], exp = c.Q_exp[i];
            if (got == exp) continue;
            double v = s == 0.0 ? 0.0 : (double)c.X[i] / s;
            bool exact_tie = s != 0.0 && std::fabs(v - std::floor(v) - 0.5) < 1e-12;
            bool ok = !exact_tie && std::fabs((double)got - v) <= 0.5 + 2e-5 * std::max(1.0, std::fabs(v));
            if (!ok) {
                char b[260];
                snprintf(b, sizeof b, "Q[%d][%d] = %d but x / scale = %.9g (X = %.9g, scale = %.9g): expected %d%s",
                         r, j, got, v, (double)c.X[i], s, exp, exact_tie ? " (an exact tie: round half to even)" : "");
                msg = b; return false;
            }
        }
    }
    return true;
}

// Custom generator: rows of different kinds, to attack the usual bugs.
//   r % 6 == 0: all zeros (scale 0)       1: normal, plus one huge outlier (most values quantize to 0 or +-1)
//   2: all values negative                 3: tiny magnitudes (~1e-20)     4: huge magnitudes (~1e20)   5: plain normal
inline void gen_quant_rows(Case& c, std::mt19937& rng) {
    c.X.assign((size_t)c.M * c.N, 0.0f);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int r = 0; r < c.M; ++r) {
        float* x = &c.X[(size_t)r * c.N];
        int kind = r % 6;
        for (int j = 0; j < c.N; ++j) {
            float v = nd(rng);
            switch (kind) {
                case 0: v = 0.0f; break;
                case 1: break;
                case 2: v = -(std::fabs(v) + 0.25f); break;
                case 3: v *= 1e-20f; break;
                case 4: v *= 1e20f; break;
                default: break;
            }
            x[j] = v;
        }
        if (kind == 1) x[rng() % c.N] = (rng() & 1 ? 1.0f : -1.0f) * 1000.0f;
    }
}
