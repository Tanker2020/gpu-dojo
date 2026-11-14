// CPU reference: sort ascending (unsigned 32-bit keys, so equal keys are indistinguishable and the output is unique).
inline void reference(const unsigned int* input, unsigned int* output, int N) {
    std::vector<unsigned int> v(input, input + N);
    std::sort(v.begin(), v.end());
    for (int i = 0; i < N; ++i) output[i] = v[i];
}

// Custom generators: structured key sets that break typical radix / bucket sorts. All fill c.input (N keys).
inline void arena_keys(Case& c, std::mt19937& rng, int mode) {
    const int n = c.N;
    c.input.resize(n);
    std::vector<unsigned int>& a = c.input;
    unsigned int small_set[5] = {rng(), rng(), 0u, 0xFFFFFFFFu, 0x80000000u};
    for (int i = 0; i < n; ++i) {
        unsigned int r = rng();
        switch (mode) {
            case 0: a[i] = r; break;                                           // uniform over all 32 bits
            case 1: a[i] = 0x00ABCDEFu | (r << 24); break;                     // only the TOP byte differs
            case 2: a[i] = 0xDEADBE00u | (r & 255u); break;                    // only the LOW byte differs
            case 3: a[i] = (r & 1u) ? 0xFFFFFFFFu : 0u; break;                 // only the two extreme values
            case 4: a[i] = (rng() % 10 != 0) ? 0x13572468u : r; break;         // 90% one key, 10% random (heavy skew)
            case 5: a[i] = small_set[r % 5]; break;                            // five distinct values
            case 6: a[i] = 0xFFFFFFFFu; break;                                 // all equal, and the largest key
            case 7: a[i] = r % 1000u; break;                                   // small keys: the top three bytes are all zero
            case 8: a[i] = r; break;                                           // sorted / reverse sorted: handled below
            case 9: a[i] = r; break;
        }
    }
    if (mode == 8) std::sort(a.begin(), a.end());
    if (mode == 9) std::sort(a.begin(), a.end(), std::greater<unsigned int>());
}
inline void gen_keys_random(Case& c, std::mt19937& r)  { arena_keys(c, r, 0); }
inline void gen_keys_top(Case& c, std::mt19937& r)     { arena_keys(c, r, 1); }
inline void gen_keys_low(Case& c, std::mt19937& r)     { arena_keys(c, r, 2); }
inline void gen_keys_ends(Case& c, std::mt19937& r)    { arena_keys(c, r, 3); }
inline void gen_keys_skew(Case& c, std::mt19937& r)    { arena_keys(c, r, 4); }
inline void gen_keys_few(Case& c, std::mt19937& r)     { arena_keys(c, r, 5); }
inline void gen_keys_same(Case& c, std::mt19937& r)    { arena_keys(c, r, 6); }
inline void gen_keys_small(Case& c, std::mt19937& r)   { arena_keys(c, r, 7); }
inline void gen_keys_sorted(Case& c, std::mt19937& r)  { arena_keys(c, r, 8); }
inline void gen_keys_reverse(Case& c, std::mt19937& r) { arena_keys(c, r, 9); }
