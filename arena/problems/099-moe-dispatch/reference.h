// CPU reference: stable counting sort of the tokens by expert id.
//   offsets[e] = number of tokens routed to experts < e  (offsets[E] = T);   within an expert, tokens keep their original order;
//   src[slot] = the original index of the token placed at `slot`;   y row `slot` = x row src[slot].
inline void reference(const float* x, const int* expert, float* y, int* src, int* offsets, int T, int H, int E) {
    std::vector<int> cnt(E + 1, 0);
    for (int i = 0; i < T; ++i) cnt[expert[i] + 1]++;
    for (int e = 0; e < E; ++e) cnt[e + 1] += cnt[e];
    for (int e = 0; e <= E; ++e) offsets[e] = cnt[e];
    std::vector<int> cur(cnt.begin(), cnt.end() - 1);
    for (int i = 0; i < T; ++i) {
        const int slot = cur[expert[i]]++;
        src[slot] = i;
        for (int j = 0; j < H; ++j) y[(size_t)slot * H + j] = x[(size_t)i * H + j];
    }
}
