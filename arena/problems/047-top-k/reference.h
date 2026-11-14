// CPU reference: the k largest values (descending) and, for ties, the smallest indices.
inline void reference(const float* input, float* values, int* indices, int N, int k) {
    std::vector<int> idx(N);
    for (int i = 0; i < N; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return input[a] > input[b] || (input[a] == input[b] && a < b);
    });
    for (int i = 0; i < k; ++i) { values[i] = input[idx[i]]; indices[i] = idx[i]; }
}

// Custom checker for `indices`: with ties, several index sets are valid. Each index must be in range,
// distinct, and point at the value reported at the same position.
inline bool check_indices(const Case& c, std::string& msg) {
    std::vector<char> seen(c.N, 0);
    for (int i = 0; i < c.k; ++i) {
        int id = c.indices_got[i];
        char b[200];
        if (id < 0 || id >= c.N) {
            snprintf(b, sizeof b, "indices[%d] = %d is out of range [0, %d)", i, id, c.N);
            msg = b; return false;
        }
        if (seen[id]) {
            snprintf(b, sizeof b, "indices[%d] = %d appears more than once", i, id);
            msg = b; return false;
        }
        seen[id] = 1;
        if (c.input[id] != c.values_got[i]) {
            snprintf(b, sizeof b, "indices[%d] = %d but input[%d] = %.9g differs from values[%d] = %.9g",
                     i, id, id, (double)c.input[id], i, (double)c.values_got[i]);
            msg = b; return false;
        }
    }
    return true;
}
