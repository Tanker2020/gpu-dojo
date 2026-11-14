// CPU reference: keep x > 0, in order.
inline void reference(const float* input, float* out, int* count, int N) {
    int k = 0;
    for (int i = 0; i < N; ++i)
        if (input[i] > 0.0f) out[k++] = input[i];
    count[0] = k;
}

// Custom checker for `out`: only the first `k` entries (k = the correct count) are compared, exactly.
inline bool check_out(const Case& c, std::string& msg) {
    int k = c.count_exp[0];
    for (int i = 0; i < k; ++i) {
        if (c.out_got[i] != c.out_exp[i]) {
            char b[200];
            snprintf(b, sizeof b, "out[%d] is %.9g but should be %.9g (the %d-th positive input, in the original order); only out[0..%d) is compared",
                     i, (double)c.out_got[i], (double)c.out_exp[i], i + 1, k);
            msg = b;
            return false;
        }
    }
    return true;
}

// Custom generators (they only fill `input`, which has N entries).
inline void gen_last_only(Case& c, std::mt19937& rng) {          // negative everywhere except the last element
    std::uniform_real_distribution<float> u(-5.f, -0.01f);
    c.input.resize(c.N);
    for (int i = 0; i < c.N; ++i) c.input[i] = u(rng);
    c.input[c.N - 1] = 7.f;
}
inline void gen_first_only(Case& c, std::mt19937& rng) {         // negative everywhere except the first element
    std::uniform_real_distribution<float> u(-5.f, -0.01f);
    c.input.resize(c.N);
    for (int i = 0; i < c.N; ++i) c.input[i] = u(rng);
    c.input[0] = 7.f;
}
inline void gen_distinct_half(Case& c, std::mt19937& rng) {      // value = +-(i+1): distinct, so any misplacement shows
    c.input.resize(c.N);
    for (int i = 0; i < c.N; ++i) c.input[i] = (rng() & 1) ? (float)(i + 1) : -(float)(i + 1);
}
