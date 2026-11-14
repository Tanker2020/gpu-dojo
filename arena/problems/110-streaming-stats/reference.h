// Host reference for 110: per-batch summaries computed with a two-pass algorithm in long double, merged with Chan's
// formula in long double. Same API as the GPU one, just on the host. A summary is {count, mean, M2, min, max}.
#include <algorithm>
#include <cstddef>
#include <vector>
struct RefSummary {
    long double n = 0, mean = 0, m2 = 0; double mn = 0, mx = 0;
    static RefSummary of(const float* x, int cnt) {
        RefSummary s;
        if (cnt <= 0) return s;
        long double sum = 0;
        s.mn = s.mx = x[0];
        for (int i = 0; i < cnt; ++i) { sum += x[i]; s.mn = std::min<double>(s.mn, x[i]); s.mx = std::max<double>(s.mx, x[i]); }
        s.n = cnt; s.mean = sum / cnt;
        for (int i = 0; i < cnt; ++i) { long double d = x[i] - s.mean; s.m2 += d * d; }
        return s;
    }
    void merge(const RefSummary& o) {
        if (o.n == 0) return;
        if (n == 0) { *this = o; return; }
        long double nn = n + o.n, d = o.mean - mean;
        mean += d * o.n / nn;
        m2 += o.m2 + d * d * n * o.n / nn;
        n = nn; mn = std::min(mn, o.mn); mx = std::max(mx, o.mx);
    }
    // out = {count, mean, variance (population, M2 / count), min, max}; all zeros when count == 0
    void out(double* o) const { o[0] = (double)n; o[1] = n ? (double)mean : 0; o[2] = n ? (double)(m2 / n) : 0; o[3] = n ? mn : 0; o[4] = n ? mx : 0; }
};
struct RefStats {
    int window;
    std::vector<RefSummary> batches;                  // one per push (empty pushes included)
    explicit RefStats(int w) : window(w) {}
    void push(const float* x, int n) { batches.push_back(RefSummary::of(x, n)); }
    void query(double* all, double* recent) const {
        RefSummary a, r;
        for (size_t i = 0; i < batches.size(); ++i) {
            a.merge(batches[i]);
            if (i + window >= batches.size()) r.merge(batches[i]);
        }
        a.out(all); r.out(recent);
    }
};
