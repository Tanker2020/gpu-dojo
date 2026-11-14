// CPU reference: a running sum in double precision that restarts at every segment head.
inline void reference(const float* values, const uint8_t* flags, float* output, int N) {
    double s = 0;
    for (int i = 0; i < N; ++i) {
        if (i == 0 || flags[i]) s = 0;
        s += values[i];
        output[i] = (float)s;
    }
}

// Custom checker: |got[i] - S[i]| <= 1e-5 * (sum of |values| of the segment so far) + 1e-4, S the exact segmented sum.
inline bool check_output(const Case& c, std::string& msg) {
    double s = 0, sabs = 0;
    for (int i = 0; i < c.N; ++i) {
        if (i == 0 || c.flags[i]) { s = 0; sabs = 0; }
        s += (double)c.values[i];
        sabs += std::fabs((double)c.values[i]);
        double got = c.output_got[i];
        double tol = 1e-5 * sabs + 1e-4;
        if (!std::isfinite(got) || std::fabs(got - s) > tol) {
            char b[240];
            snprintf(b, sizeof b, "output[%d] is %.9g but the exact segmented sum is %.9g (|error| %.4g > allowed %.4g)",
                     i, got, s, std::fabs(got - s), tol);
            msg = b;
            return false;
        }
    }
    return true;
}

// Custom generators for the flags (they only fill `flags`, which has N entries).
inline void gen_heads_tile_start(Case& c, std::mt19937&) {      // a head at every multiple of 2048
    c.flags.assign(c.N, 0);
    for (int i = 0; i < c.N; i += 2048) c.flags[i] = 1;
}
inline void gen_heads_tile_end(Case& c, std::mt19937&) {        // a head at the last element of every 2048-tile
    c.flags.assign(c.N, 0);
    for (int i = 2047; i < c.N; i += 2048) c.flags[i] = 1;
}
inline void gen_heads_rare(Case& c, std::mt19937& rng) {        // about N / 50000 heads at random positions
    c.flags.assign(c.N, 0);
    for (int k = 0; k < c.N / 50000; ++k) c.flags[rng() % (unsigned)c.N] = 1;
}
