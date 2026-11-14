// CPU reference: out[i] = src[idx[i]]
inline void reference(const float* src, const int* idx, float* out, int M, int N) {
    for (int i = 0; i < N; ++i) out[i] = src[idx[i]];
}
// Custom generator for idx: uniformly random in [0, M), with the two extreme indices 0 and M-1
// forced often (so a missing bounds consideration at either end shows up).
inline void gen_gather(Case& c, std::mt19937& rng) {
    c.idx.resize(c.N);
    for (int i = 0; i < c.N; ++i) {
        unsigned r = rng();
        if ((r & 15u) == 0) c.idx[i] = 0;
        else if ((r & 15u) == 1) c.idx[i] = c.M - 1;
        else c.idx[i] = (int)((rng() >> 1) % (unsigned)c.M);
    }
}
