// CPU reference: `rounds` applications of FNV-1a over the 4 little-endian bytes.
inline unsigned int fnv_round(unsigned int v) {
    unsigned int h = 2166136261u;
    for (int k = 0; k < 4; ++k) { h ^= (v >> (8 * k)) & 0xFFu; h *= 16777619u; }
    return h;
}
inline void reference(const unsigned int* input, unsigned int* out, int rounds, int N) {
    for (int i = 0; i < N; ++i) {
        unsigned int v = input[i];
        for (int r = 0; r < rounds; ++r) v = fnv_round(v);
        out[i] = v;
    }
}
