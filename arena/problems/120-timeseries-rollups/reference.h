// Host reference for 120: per-(sensor, bucket) aggregates. A reading (sensor s, time t, value v) lands in bucket t / W.
// A query asks for the sensors lo..hi and the buckets blo..bhi (all inclusive) and gets count, sum, min and max of the readings there.
// An empty selection gives count = 0, sum = 0, min = max = 0.
#include <algorithm>
#include <cstdint>
#include <vector>
struct TSRes { long long cnt; double sum; float mn, mx; };
struct RefTS {
    int S, B, W;
    std::vector<int> cnt; std::vector<double> sum; std::vector<float> mn, mx;     // S x B cells
    // acceleration structures for the big test (built lazily, invalidated by ingest)
    bool fast = false;
    std::vector<long long> pc; std::vector<double> psum;                           // 2D prefix sums, (S+1) x (B+1)
    std::vector<float> bmn, bmx; int nblk = 0; static const int BL = 32;           // per-sensor block min/max over 32 buckets
    RefTS(int s, int b, int w) : S(s), B(b), W(w), cnt((size_t)s * b, 0), sum((size_t)s * b, 0.0), mn((size_t)s * b, 0.f), mx((size_t)s * b, 0.f) {}
    void ingest(const int* sensor, const int* time, const float* val, int n) {
        fast = false;
        for (int i = 0; i < n; ++i) {
            size_t c = (size_t)sensor[i] * B + time[i] / W;
            if (cnt[c] == 0) mn[c] = mx[c] = val[i]; else { mn[c] = std::min(mn[c], val[i]); mx[c] = std::max(mx[c], val[i]); }
            cnt[c]++; sum[c] += val[i];
        }
    }
    TSRes query(int slo, int shi, int blo, int bhi) const {      // brute force over the rectangle of cells
        TSRes r{0, 0.0, 0.f, 0.f};
        for (int s = slo; s <= shi; ++s)
            for (int b = blo; b <= bhi; ++b) {
                size_t c = (size_t)s * B + b;
                if (!cnt[c]) continue;
                if (!r.cnt) { r.mn = mn[c]; r.mx = mx[c]; } else { r.mn = std::min(r.mn, mn[c]); r.mx = std::max(r.mx, mx[c]); }
                r.cnt += cnt[c]; r.sum += sum[c];
            }
        return r;
    }
    void prepare() {
        if (fast) return;
        size_t W1 = B + 1;
        pc.assign((size_t)(S + 1) * W1, 0); psum.assign((size_t)(S + 1) * W1, 0.0);
        for (int s = 0; s < S; ++s)
            for (int b = 0; b < B; ++b) {
                size_t c = (size_t)s * B + b, p = (size_t)(s + 1) * W1 + b + 1;
                pc[p] = cnt[c] + pc[p - 1] + pc[p - W1] - pc[p - W1 - 1];
                psum[p] = sum[c] + psum[p - 1] + psum[p - W1] - psum[p - W1 - 1];
            }
        nblk = (B + BL - 1) / BL;
        bmn.assign((size_t)S * nblk, 0.f); bmx.assign((size_t)S * nblk, 0.f);
        for (int s = 0; s < S; ++s)
            for (int k = 0; k < nblk; ++k) {
                bool any = false; float a = 0, z = 0;
                for (int b = k * BL; b < std::min(B, (k + 1) * BL); ++b) {
                    size_t c = (size_t)s * B + b;
                    if (!cnt[c]) continue;
                    if (!any) { a = mn[c]; z = mx[c]; any = true; } else { a = std::min(a, mn[c]); z = std::max(z, mx[c]); }
                }
                // an empty block is marked with min > max
                bmn[(size_t)s * nblk + k] = any ? a : 1e30f; bmx[(size_t)s * nblk + k] = any ? z : -1e30f;
            }
        fast = true;
    }
    TSRes query_fast(int slo, int shi, int blo, int bhi) {      // O(1) for count/sum, O(sensors x (64 + B/32)) for min/max
        prepare();
        size_t W1 = B + 1;
        auto P = [&](const std::vector<long long>& v, int s, int b) { return v[(size_t)s * W1 + b]; };
        TSRes r{0, 0.0, 0.f, 0.f};
        r.cnt = P(pc, shi + 1, bhi + 1) - P(pc, slo, bhi + 1) - P(pc, shi + 1, blo) + P(pc, slo, blo);
        r.sum = psum[(size_t)(shi + 1) * W1 + bhi + 1] - psum[(size_t)slo * W1 + bhi + 1] - psum[(size_t)(shi + 1) * W1 + blo] + psum[(size_t)slo * W1 + blo];
        if (!r.cnt) { r.sum = 0.0; return r; }
        float a = 1e30f, z = -1e30f;
        for (int s = slo; s <= shi; ++s) {
            int b = blo;
            while (b <= bhi) {
                if (b % BL == 0 && b + BL - 1 <= bhi) { a = std::min(a, bmn[(size_t)s * nblk + b / BL]); z = std::max(z, bmx[(size_t)s * nblk + b / BL]); b += BL; }
                else { size_t c = (size_t)s * B + b; if (cnt[c]) { a = std::min(a, mn[c]); z = std::max(z, mx[c]); } ++b; }
            }
        }
        r.mn = a; r.mx = z;
        return r;
    }
};
