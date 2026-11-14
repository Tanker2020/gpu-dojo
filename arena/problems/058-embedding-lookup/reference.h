// CPU reference: gather rows; negative ids give zero rows.
inline void reference(const int* ids, const float* table, float* out, int T, int V, int D) {
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d)
            out[(size_t)t * D + d] = ids[t] < 0 ? 0.0f : table[(size_t)ids[t] * D + d];
}

// Custom generator for ids: uniform over [0, V), about 1 token in 16 is padding (-1), and about 1 in 8 repeats
// the previous token's id (duplicates are common in real text).
inline void gen_ids(Case& c, std::mt19937& rng) {
    c.ids.resize((size_t)c.T);
    for (int t = 0; t < c.T; ++t) {
        unsigned r = rng();
        if (r % 16 == 0) c.ids[t] = -1;
        else if (r % 8 == 1 && t > 0 && c.ids[t - 1] >= 0) c.ids[t] = c.ids[t - 1];
        else c.ids[t] = (int)(rng() % (unsigned)c.V);
    }
}
