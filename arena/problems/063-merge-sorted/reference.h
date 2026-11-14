// CPU reference: std::merge.
inline void reference(const float* A, const float* B, float* out, int n, int m) {
    std::merge(A, A + n, B, B + m, out);
}

// Sorted integer-valued floats with many duplicates: values in [0, (n + m) / 8] for both arrays.
inline void gen_sorted_ints(Case& c, std::mt19937& rng) {
    int range = (c.n + c.m) / 8 + 1;
    c.A.resize((size_t)c.n); c.B.resize((size_t)c.m);
    for (auto& x : c.A) x = (float)(rng() % (unsigned)range);
    for (auto& x : c.B) x = (float)(rng() % (unsigned)range);
    std::sort(c.A.begin(), c.A.end());
    std::sort(c.B.begin(), c.B.end());
}
