// CPU reference: greedy non-maximum suppression.  Boxes (x1, y1, x2, y2) have integer coordinates in [0, 512] stored as floats, x1 <= x2, y1 <= y2.
// Order: score descending, ties by index ascending.  Walk the order; a box is kept unless some already KEPT box suppresses it; a box suppresses
// another when inter > thr * union (area = (x2 - x1) * (y2 - y1), union = area_a + area_b - inter), i.e. IoU > thr without a division (a pair with
// union 0, both boxes of zero area, never suppresses).  All quantities are integers below 2^24 times a multiple of 1/16: exact in float and double.
inline bool nms_suppresses(const float* a, const float* b, double thr) {
    const double w = std::max(0.0, (double)std::min(a[2], b[2]) - (double)std::max(a[0], b[0]));
    const double h = std::max(0.0, (double)std::min(a[3], b[3]) - (double)std::max(a[1], b[1]));
    const double inter = w * h;
    const double aa = ((double)a[2] - a[0]) * ((double)a[3] - a[1]), ab = ((double)b[2] - b[0]) * ((double)b[3] - b[1]);
    return inter > thr * (aa + ab - inter);
}
inline void reference(const float* boxes, const float* scores, int* keep, int* count, int N, float thr) {
    std::vector<int> ord(N);
    for (int i = 0; i < N; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b] || (scores[a] == scores[b] && a < b); });
    std::vector<int> kept;
    for (int k = 0; k < N; ++k) {
        const int i = ord[k];
        bool sup = false;
        for (int j : kept) if (nms_suppresses(boxes + 4 * (size_t)j, boxes + 4 * (size_t)i, (double)thr)) { sup = true; break; }
        if (!sup) kept.push_back(i);
    }
    for (int i = 0; i < N; ++i) keep[i] = i < (int)kept.size() ? kept[i] : -1;
    count[0] = (int)kept.size();
}

// ---- custom generators: fill boxes (N x 4) and scores (N) ------------------------------------------------------------
inline void nms_put(Case& c, int i, int x1, int y1, int x2, int y2) {
    x1 = std::max(0, std::min(512, x1)); x2 = std::max(0, std::min(512, x2)); y1 = std::max(0, std::min(512, y1)); y2 = std::max(0, std::min(512, y2));
    if (x2 < x1) std::swap(x1, x2);
    if (y2 < y1) std::swap(y1, y2);
    c.boxes[4 * (size_t)i + 0] = (float)x1; c.boxes[4 * (size_t)i + 1] = (float)y1; c.boxes[4 * (size_t)i + 2] = (float)x2; c.boxes[4 * (size_t)i + 3] = (float)y2;
}
// mode 0 clusters: about N/12 objects, every object has ~12 jittered boxes (a detector's output); scores unique-ish
// mode 1 sparse: small random boxes, few overlaps (most boxes survive)
// mode 2 chains: chains of up to 100 boxes, each box shifted by s and 3s wide: consecutive boxes have IoU 1/2, boxes two apart 1/5, three apart 0; scores decrease
//                along the chain, the index order is shuffled: suppression must not depend on boxes that were themselves suppressed
// mode 3 nested: concentric boxes [i, i, 512 - i, 512 - i] in shuffled order
// mode 4 degenerate: half of the boxes have zero width and/or height (points, lines), some duplicated, the rest are clusters
// mode 5 duplicates: groups of identical boxes with identical scores (the lowest index must win), plus tie-heavy scores everywhere
// mode 6 grid: boxes of 32 x 32 on a 16 x 16 grid each shifted by 0..16: neighbours overlap by various amounts
// scores: modes 1, 5 and 6 draw from a small set of values (many ties); the others are distinct floats
inline void nms_gen(Case& c, std::mt19937& rng, int mode) {
    const int N = c.N;
    c.boxes.assign((size_t)N * 4, 0.f);
    c.scores.assign(N, 0.f);
    auto uni = [&](int n) { return (int)(rng() % (unsigned)n); };
    auto distinct = [&](int i) { return (float)(1 + uni(1 << 20)) / 1048576.0f + 1e-6f * (i % 7); };
    switch (mode) {
        case 0: {
            int objs = std::max(1, N / 12);
            std::vector<int> cx(objs), cy(objs), sw(objs), sh(objs);
            for (int o = 0; o < objs; ++o) { sw[o] = 16 + uni(100); sh[o] = 16 + uni(100); cx[o] = uni(512 - sw[o]); cy[o] = uni(512 - sh[o]); }
            for (int i = 0; i < N; ++i) { int o = uni(objs); int j = 10; nms_put(c, i, cx[o] + uni(j) - 5, cy[o] + uni(j) - 5, cx[o] + sw[o] + uni(j) - 5, cy[o] + sh[o] + uni(j) - 5); c.scores[i] = distinct(i); }
            break;
        }
        case 1: for (int i = 0; i < N; ++i) { int x = uni(500), y = uni(500), w = 4 + uni(24), h = 4 + uni(24); nms_put(c, i, x, y, x + w, y + h); c.scores[i] = (float)uni(8); } break;
        case 2: {
            const int L = 100, s = 4, h = 4;
            std::vector<int> perm(N);
            for (int i = 0; i < N; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < N; ++k) {
                int chain = k / L, pos = k % L, band = chain % 100;
                int x = s * pos, y = band * 5;
                int i = perm[k];
                nms_put(c, i, x, y, x + 3 * s, y + h);
                c.scores[i] = 1000.0f - (float)pos;                                  // decreasing along a chain (needs N <= 10,000: one band per chain)
            }
            break;
        }
        case 3: {
            std::vector<int> perm(N);
            for (int i = 0; i < N; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < N; ++k) { int m = k % 250; nms_put(c, perm[k], m, m, 512 - m, 512 - m); c.scores[perm[k]] = distinct(k); }
            break;
        }
        case 4: {
            for (int i = 0; i < N; ++i) {
                int x = uni(500), y = uni(500), w = 8 + uni(40), h = 8 + uni(40);
                switch (uni(4)) {
                    case 0: nms_put(c, i, x, y, x, y + h); break;          // zero width
                    case 1: nms_put(c, i, x, y, x + w, y); break;          // zero height
                    case 2: nms_put(c, i, x, y, x, y); break;              // a point
                    default: nms_put(c, i, x, y, x + w, y + h); break;
                }
                c.scores[i] = (float)uni(16);
            }
            // a few exact copies of zero-area boxes and of a normal box (identical zero-area boxes never suppress each other; identical normal boxes do)
            for (int i = 1; i < N; i += 7) for (int q = 0; q < 4; ++q) c.boxes[4 * (size_t)i + q] = c.boxes[4 * (size_t)(i - 1) + q];
            break;
        }
        case 5: {
            for (int i = 0; i < N; ) {
                int g = 1 + uni(6), x = uni(480), y = uni(480), w = 4 + uni(30), h = 4 + uni(30);
                float sc = (float)uni(4);
                for (int q = 0; q < g && i < N; ++q, ++i) { nms_put(c, i, x, y, x + w, y + h); c.scores[i] = sc; }
            }
            // shuffle the rows so that copies are not adjacent
            for (int i = N - 1; i > 0; --i) { int j = uni(i + 1); for (int q = 0; q < 4; ++q) std::swap(c.boxes[4 * (size_t)i + q], c.boxes[4 * (size_t)j + q]); std::swap(c.scores[i], c.scores[j]); }
            break;
        }
        default: {
            for (int i = 0; i < N; ++i) { int gx = (i % 16) * 30, gy = ((i / 16) % 16) * 30; nms_put(c, i, gx + uni(17), gy + uni(17), gx + 32 + uni(17), gy + 32 + uni(17)); c.scores[i] = (float)uni(6); }
            break;
        }
    }
}
inline void gen_nms_clusters(Case& c, std::mt19937& r)  { nms_gen(c, r, 0); }
inline void gen_nms_sparse(Case& c, std::mt19937& r)    { nms_gen(c, r, 1); }
inline void gen_nms_chains(Case& c, std::mt19937& r)    { nms_gen(c, r, 2); }
inline void gen_nms_nested(Case& c, std::mt19937& r)    { nms_gen(c, r, 3); }
inline void gen_nms_degenerate(Case& c, std::mt19937& r){ nms_gen(c, r, 4); }
inline void gen_nms_duplicates(Case& c, std::mt19937& r){ nms_gen(c, r, 5); }
inline void gen_nms_grid(Case& c, std::mt19937& r)      { nms_gen(c, r, 6); }
