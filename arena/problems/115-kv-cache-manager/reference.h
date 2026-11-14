// Host reference for 115: a paged KV cache. Pages are the unit of allocation; a sequence of `len` tokens needs ceil(len / page_size)
// pages. Attention is plain softmax attention per head, computed in double.
#include <cmath>
#include <map>
#include <vector>
struct RefKV {
    int P, ps, H, D;
    int used_pages = 0;
    struct S { std::vector<float> k, v; int len = 0; };   // k, v: len x H x D
    std::map<int, S> seqs;
    RefKV(int pages, int page_size, int heads, int dim) : P(pages), ps(page_size), H(heads), D(dim) {}
    static int pages_of(int len, int ps) { return (len + ps - 1) / ps; }
    // returns tokens if they fit (enough free pages for the new ones), else 0 and nothing changes
    int append(int seq, const float* k, const float* v, int tokens) {
        if (tokens <= 0) return 0;
        S& s = seqs[seq];
        int add = pages_of(s.len + tokens, ps) - pages_of(s.len, ps);
        if (used_pages + add > P) { if (s.len == 0) seqs.erase(seq); return 0; }
        used_pages += add;
        s.k.insert(s.k.end(), k, k + (size_t)tokens * H * D);
        s.v.insert(s.v.end(), v, v + (size_t)tokens * H * D);
        s.len += tokens;
        return tokens;
    }
    void free_seq(int seq) {
        auto it = seqs.find(seq);
        if (it == seqs.end()) return;
        used_pages -= pages_of(it->second.len, ps);
        seqs.erase(it);
    }
    int free_pages() const { return P - used_pages; }
    int len(int seq) const { auto it = seqs.find(seq); return it == seqs.end() ? 0 : it->second.len; }
    // out: H x D. Unknown or empty sequence: zeros.
    void attend(int seq, const float* q, float* out) const {
        auto it = seqs.find(seq);
        for (int i = 0; i < H * D; ++i) out[i] = 0;
        if (it == seqs.end() || it->second.len == 0) return;
        const S& s = it->second;
        std::vector<double> sc(s.len), acc(D);
        for (int h = 0; h < H; ++h) {
            double m = -1e300;
            for (int t = 0; t < s.len; ++t) {
                double d = 0;
                for (int j = 0; j < D; ++j) d += (double)q[h * D + j] * s.k[((size_t)t * H + h) * D + j];
                sc[t] = d / std::sqrt((double)D);
                m = std::max(m, sc[t]);
            }
            double l = 0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int t = 0; t < s.len; ++t) {
                double w = std::exp(sc[t] - m);
                l += w;
                for (int j = 0; j < D; ++j) acc[j] += w * s.v[((size_t)t * H + h) * D + j];
            }
            for (int j = 0; j < D; ++j) out[h * D + j] = (float)(acc[j] / l);
        }
    }
};
