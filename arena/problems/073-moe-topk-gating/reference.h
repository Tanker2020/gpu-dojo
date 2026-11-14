// CPU reference: top-k experts per token (ties -> lower index), weights = softmax over the selected logits, in double.
inline void reference(const float* logits, int* indices, float* weights, int T, int E, int k) {
    std::vector<int> idx(E);
    for (int t = 0; t < T; ++t) {
        const float* l = logits + (size_t)t * E;
        for (int i = 0; i < E; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
        double mx = l[idx[0]], sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double)l[idx[i]] - mx);
        for (int i = 0; i < k; ++i) {
            indices[(size_t)t * k + i] = idx[i];
            weights[(size_t)t * k + i] = (float)(std::exp((double)l[idx[i]] - mx) / sum);
        }
    }
}
