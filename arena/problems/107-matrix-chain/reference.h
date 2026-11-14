// CPU reference for 107: the product A_1 ... A_k, A_i of shape d[i-1] x d[i], matrices packed row-major back to back
// (matrix i starts after all earlier ones).  The product is evaluated in the order that minimizes the number of
// scalar multiplications (classic O(k^3) dynamic program), accumulating in float with the cache-friendly i-k-j loop.
#include <vector>
#include <cstddef>
#include <cstring>
#include <algorithm>
#include <functional>

// split[i][j] = m: the best way to multiply A_i..A_j (0-based, inclusive) is (A_i..A_m)(A_{m+1}..A_j)
inline void chain_split(const int* d, int k, std::vector<std::vector<int>>& split, long long* cost_out = nullptr) {
    std::vector<std::vector<long long>> c(k, std::vector<long long>(k, 0));
    split.assign(k, std::vector<int>(k, 0));
    for (int len = 2; len <= k; ++len)
        for (int i = 0; i + len - 1 < k; ++i) {
            int j = i + len - 1;
            c[i][j] = -1;
            for (int m = i; m < j; ++m) {
                long long v = c[i][m] + c[m + 1][j] + (long long)d[i] * d[m + 1] * d[j + 1];
                if (c[i][j] < 0 || v < c[i][j]) { c[i][j] = v; split[i][j] = m; }
            }
        }
    if (cost_out) *cost_out = k ? c[0][k - 1] : 0;
}

inline void reference(const float* mats, const int* d, int k, float* out) {
    std::vector<size_t> off(k + 1, 0);
    for (int i = 0; i < k; ++i) off[i + 1] = off[i] + (size_t)d[i] * d[i + 1];
    std::vector<std::vector<int>> split;
    chain_split(d, k, split);
    std::function<std::vector<float>(int, int)> ev = [&](int i, int j) -> std::vector<float> {
        if (i == j) return std::vector<float>(mats + off[i], mats + off[i + 1]);
        int m = split[i][j];
        std::vector<float> L = ev(i, m), R = ev(m + 1, j);
        int M = d[i], K = d[m + 1], N = d[j + 1];
        std::vector<float> C((size_t)M * N, 0.f);
        for (int r = 0; r < M; ++r)
            for (int q = 0; q < K; ++q) {
                float a = L[(size_t)r * K + q];
                const float* b = &R[(size_t)q * N];
                float* c = &C[(size_t)r * N];
                for (int x = 0; x < N; ++x) c[x] += a * b[x];
            }
        return C;
    };
    std::vector<float> res = ev(0, k - 1);
    memcpy(out, res.data(), res.size() * sizeof(float));
}
