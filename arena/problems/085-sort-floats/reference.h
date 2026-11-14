// CPU reference: sort ascending by value (std::sort on floats; -0.0 and +0.0 compare equal, so their relative order is unspecified,
// which is why the output is compared by the custom checker below and not element by element).
inline void reference(const float* input, float* output, int N) {
    std::vector<float> v(input, input + N);
    std::sort(v.begin(), v.end());
    for (int i = 0; i < N; ++i) output[i] = v[i];
}

inline unsigned int arena_bits(float f) { unsigned int u; std::memcpy(&u, &f, 4); return u; }
inline float arena_float(unsigned int u) { float f; std::memcpy(&f, &u, 4); return f; }
inline unsigned long long arena_mix(unsigned long long x) {   // splitmix64
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Custom checker for `output`: (1) non-decreasing by value (so -0.0 and +0.0 may come in any order), (2) the output is a
// permutation of the input BIT PATTERNS (nothing lost, nothing invented, -0.0 stays -0.0). For up to 4M elements (2) is an exact
// comparison of sorted bit patterns; above that it compares two 64-bit multiset hashes (a sum and an xor of mixed bit patterns).
inline bool check_output(const Case& c, std::string& msg) {
    const int n = c.N;
    char b[240];
    for (int i = 0; i < n; ++i) {
        float x = c.output_got[i];
        if (!(x == x)) { snprintf(b, sizeof b, "output[%d] is NaN", i); msg = b; return false; }
        if (i + 1 < n && !(x <= c.output_got[i + 1])) {
            snprintf(b, sizeof b, "not sorted: output[%d] = %.9g is larger than output[%d] = %.9g", i, (double)x, i + 1, (double)c.output_got[i + 1]);
            msg = b; return false;
        }
    }
    if (n <= 4000000) {
        std::vector<unsigned int> a(n), g(n);
        for (int i = 0; i < n; ++i) { a[i] = arena_bits(c.input[i]); g[i] = arena_bits(c.output_got[i]); }
        std::sort(a.begin(), a.end()); std::sort(g.begin(), g.end());
        for (int i = 0; i < n; ++i) if (a[i] != g[i]) {
            snprintf(b, sizeof b, "output is not a permutation of the input: the sorted bit patterns first differ at rank %d (input has %.9g (0x%08x), output has %.9g (0x%08x))",
                     i, (double)arena_float(a[i]), a[i], (double)arena_float(g[i]), g[i]);
            msg = b; return false;
        }
    } else {
        unsigned long long s1 = 0, x1 = 0, s2 = 0, x2 = 0;
        for (int i = 0; i < n; ++i) {
            unsigned long long m1 = arena_mix(arena_bits(c.input[i])), m2 = arena_mix(arena_bits(c.output_got[i]));
            s1 += m1; x1 ^= m1 * 31; s2 += m2; x2 ^= m2 * 31;
        }
        if (s1 != s2 || x1 != x2) { msg = "output is not a permutation of the input (multiset hash mismatch)"; return false; }
    }
    return true;
}

// Custom generators. Never NaN.
inline float arena_finite(std::mt19937& rng) {                 // any finite float, log-uniform-ish magnitude
    for (;;) { unsigned int u = rng(); if (((u >> 23) & 255u) != 255u) return arena_float(u); }
}
inline void arena_floats(Case& c, std::mt19937& rng, int mode) {
    const int n = c.N;
    c.input.resize(n);
    std::vector<float>& a = c.input;
    const float ext[12] = {3.4028235e38f, -3.4028235e38f, 1.17549435e-38f, -1.17549435e-38f, 1.40129846e-45f, -1.40129846e-45f,
                           0.0f, -0.0f, INFINITY, -INFINITY, 1.0f, -1.0f};
    for (int i = 0; i < n; ++i) {
        unsigned int r = rng();
        switch (mode) {
            case 0: a[i] = (float)(((double)rng() / 4294967296.0 - 0.5) * 2000.0); break;         // mixed signs, |x| < 1000
            case 1: a[i] = -(float)((double)(r >> 8) / 16777216.0 * 100.0 + 0.001); break;        // all negative
            case 2: a[i] = (r % 7 == 0) ? 1.0f : (r % 7 == 1) ? -1.0f : (r & 1) ? -0.0f : 0.0f; break;   // many -0.0 and +0.0
            case 3: a[i] = arena_float((r & 0x007FFFFFu) | ((rng() & 1u) << 31)); break;          // denormals (and zeros), both signs
            case 4: a[i] = (r % 4 == 0) ? INFINITY : (r % 4 == 1) ? -INFINITY : (float)((double)rng() / 4294967296.0 - 0.5); break;
            case 5: a[i] = arena_finite(rng); break;                                               // every exponent, both signs
            case 6: a[i] = (float)i; break;                                                        // already sorted
            case 7: a[i] = -(float)i; break;                                                       // reverse sorted
            case 8: a[i] = -0.0f; break;                                                           // all equal, and negative zero
            case 9: a[i] = ext[r % 12]; break;                                                     // the extreme values of the format
            case 10: a[i] = (float)((double)rng() / 4294967296.0 * 2.0 - 1.0); break;             // uniform [-1, 1)
        }
    }
}
inline void gen_f_mixed(Case& c, std::mt19937& r)    { arena_floats(c, r, 0); }
inline void gen_f_neg(Case& c, std::mt19937& r)      { arena_floats(c, r, 1); }
inline void gen_f_zeros(Case& c, std::mt19937& r)    { arena_floats(c, r, 2); }
inline void gen_f_denorm(Case& c, std::mt19937& r)   { arena_floats(c, r, 3); }
inline void gen_f_inf(Case& c, std::mt19937& r)      { arena_floats(c, r, 4); }
inline void gen_f_wide(Case& c, std::mt19937& r)     { arena_floats(c, r, 5); }
inline void gen_f_sorted(Case& c, std::mt19937& r)   { arena_floats(c, r, 6); }
inline void gen_f_reverse(Case& c, std::mt19937& r)  { arena_floats(c, r, 7); }
inline void gen_f_negzero(Case& c, std::mt19937& r)  { arena_floats(c, r, 8); }
inline void gen_f_extreme(Case& c, std::mt19937& r)  { arena_floats(c, r, 9); }
inline void gen_f_unit(Case& c, std::mt19937& r)     { arena_floats(c, r, 10); }
