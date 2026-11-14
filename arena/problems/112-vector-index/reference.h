// Host reference for 112: brute-force inner-product search over a std::map of live vectors.
// Vectors and queries in the tests hold small integers (stored as floats), so every inner product is an exact integer and
// the result does not depend on the summation order. Order of results: score descending, ties by the LOWER id first;
// if fewer than k vectors are live, the remaining positions are id = -1, score = 0.
#include <algorithm>
#include <map>
#include <vector>
struct RefIndex {
    int dim;
    std::map<int, std::vector<float>> vecs;
    explicit RefIndex(int d) : dim(d) {}
    void add(const float* v, const int* ids, int n) { for (int i = 0; i < n; ++i) vecs[ids[i]].assign(v + (size_t)i * dim, v + (size_t)(i + 1) * dim); }
    void remove(const int* ids, int n) { for (int i = 0; i < n; ++i) vecs.erase(ids[i]); }
    int size() const { return (int)vecs.size(); }
    void search(const float* queries, int q, int k, int* out_ids, float* out_scores) const {
        std::vector<std::pair<float, int>> sc;                      // (score, id)
        sc.reserve(vecs.size());
        for (int qi = 0; qi < q; ++qi) {
            sc.clear();
            const float* x = queries + (size_t)qi * dim;
            for (const auto& kv : vecs) {
                long long s = 0;
                for (int d = 0; d < dim; ++d) s += (long long)(int)x[d] * (int)kv.second[d];
                sc.push_back({(float)s, kv.first});
            }
            auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
            int m = std::min<int>(k, (int)sc.size());
            std::partial_sort(sc.begin(), sc.begin() + m, sc.end(), better);
            for (int j = 0; j < k; ++j) {
                out_ids[(size_t)qi * k + j] = j < m ? sc[j].second : -1;
                out_scores[(size_t)qi * k + j] = j < m ? sc[j].first : 0.f;
            }
        }
    }
};
