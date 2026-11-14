// Host reference for 118: the matrix is the sum of all added entries. (row, col) positions that received at least one entry are
// "structural": they stay in the CSR even when their sum is 0. Values are summed in double and stored as float.
#include <algorithm>
#include <cstdint>
#include <vector>
struct RefSMB {
    int rows, cols;
    std::vector<std::pair<uint64_t, double>> entries;       // (row * cols + col, value), unsorted, with duplicates
    bool canon = false;
    std::vector<int> rp, ci; std::vector<float> va;
    RefSMB(int r, int c) : rows(r), cols(c) {}
    void add(const int* r, const int* c, const float* v, int n) {
        canon = false;
        for (int i = 0; i < n; ++i) entries.push_back({(uint64_t)r[i] * cols + c[i], (double)v[i]});
    }
    // sorts the entries once and merges equal positions; afterwards `entries` holds the canonical (sorted, unique) list
    void finalize() {
        if (canon) return;
        std::stable_sort(entries.begin(), entries.end(), [](const std::pair<uint64_t, double>& a, const std::pair<uint64_t, double>& b) { return a.first < b.first; });
        std::vector<std::pair<uint64_t, double>> u;
        for (auto& e : entries) { if (!u.empty() && u.back().first == e.first) u.back().second += e.second; else u.push_back(e); }
        entries.swap(u);
        rp.assign(rows + 1, 0); ci.resize(entries.size()); va.resize(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            int r = (int)(entries[i].first / cols);
            rp[r + 1]++; ci[i] = (int)(entries[i].first % cols); va[i] = (float)entries[i].second;
        }
        for (int r = 0; r < rows; ++r) rp[r + 1] += rp[r];
        canon = true;
    }
    int nnz() { finalize(); return (int)entries.size(); }
    void spmv(const float* x, float* y) {
        finalize();
        for (int r = 0; r < rows; ++r) {
            double acc = 0;
            for (int e = rp[r]; e < rp[r + 1]; ++e) acc += (double)va[e] * x[ci[e]];
            y[r] = (float)acc;
        }
    }
};
