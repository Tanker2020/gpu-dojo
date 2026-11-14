// CPU reference: y = A x for a CSR matrix; each row is accumulated in double.
inline void reference(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                      int M, int N, int nnz) {
    for (int r = 0; r < M; ++r) {
        double s = 0;
        for (int j = row_ptr[r]; j < row_ptr[r + 1]; ++j) s += (double)values[j] * (double)x[col_idx[j]];
        y[r] = (float)s;
    }
}

// Custom generator: a CSR matrix with SKEWED row lengths. Most rows have 0..11 nonzeros, about 1 in
// 20,000 rows is "heavy" (up to 50,000 nonzeros). Columns inside a row are distinct and ascending.
// Sets the derived scalar nnz and fills row_ptr, col_idx and values.
inline void gen_csr(Case& c, std::mt19937& rng) {
    const int M = c.M, N = c.N;
    c.row_ptr.assign(M + 1, 0);
    std::vector<int> len(M);
    long long total = 0;
    for (int r = 0; r < M; ++r) {
        int l;
        if (rng() % 20000 == 0) l = 1 + (int)(rng() % 50000);
        else l = (int)(rng() % 12);
        l = std::min(l, N);
        len[r] = l;
        total += l;
        c.row_ptr[r + 1] = (int)total;
    }
    c.nnz = (int)total;
    c.col_idx.resize(total);
    c.values.resize(total);
    std::uniform_real_distribution<float> val(-1.f, 1.f);
    for (int r = 0; r < M; ++r) {
        int l = len[r];
        if (!l) continue;
        // Floyd's algorithm: l distinct columns out of N
        std::set<int> chosen;
        for (int j = N - l; j < N; ++j) {
            int t = (int)(rng() % (unsigned)(j + 1));
            if (!chosen.insert(t).second) chosen.insert(j);
        }
        int p = c.row_ptr[r];
        for (int col : chosen) { c.col_idx[p] = col; c.values[p] = val(rng); ++p; }
    }
}
