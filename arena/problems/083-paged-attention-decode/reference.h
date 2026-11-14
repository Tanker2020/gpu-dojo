// CPU reference: one decoding step of attention over a PAGED key/value cache, softmax in double.
//   Q          [B][H][d]                 the query of the new token, one per sequence and head
//   K_cache    [num_pages][page_size][H][d]   (same layout for V_cache): token t of sequence b lives in physical page
//                                       block_table[b * max_pages + t / page_size], slot t % page_size
//   seq_lens   [B]                       number of cached tokens of every sequence (>= 1)
//   output     [B][H][d]                 softmax(q . k_t / sqrt(d)) weighted sum of the v_t, over t = 0 .. seq_lens[b] - 1
inline void reference(const float* Q, const float* K_cache, const float* V_cache, const int* block_table, const int* seq_lens,
                      float* output, int B, int H, int d, int page_size, int max_pages, int num_pages) {
    (void)num_pages;
    const double scale = 1.0 / std::sqrt((double)d);
    std::vector<double> s, acc(d);
    for (int b = 0; b < B; ++b) {
        const int len = seq_lens[b];
        for (int h = 0; h < H; ++h) {
            const float* q = Q + ((size_t)b * H + h) * d;
            s.assign(len, 0.0);
            double m = -1e300;
            for (int t = 0; t < len; ++t) {
                size_t page = block_table[(size_t)b * max_pages + t / page_size], slot = t % page_size;
                const float* k = K_cache + ((page * page_size + slot) * H + h) * d;
                double dot = 0;
                for (int j = 0; j < d; ++j) dot += (double)q[j] * (double)k[j];
                s[t] = dot * scale;
                m = std::max(m, s[t]);
            }
            double l = 0;
            for (int j = 0; j < d; ++j) acc[j] = 0;
            for (int t = 0; t < len; ++t) {
                size_t page = block_table[(size_t)b * max_pages + t / page_size], slot = t % page_size;
                const float* v = V_cache + ((page * page_size + slot) * H + h) * d;
                double p = std::exp(s[t] - m);
                l += p;
                for (int j = 0; j < d; ++j) acc[j] += p * (double)v[j];
            }
            for (int j = 0; j < d; ++j) output[((size_t)b * H + h) * d + j] = (float)(acc[j] / l);
        }
    }
}

// Custom generators: a cache, its block tables and the sequence lengths.
//   mode 0  shuffled physical pages (page order inside a sequence is NOT increasing), mixed lengths
//   mode 1  as 0, but sequence b uses its physical pages in DECREASING order
//   mode 2  prefix sharing: all sequences start with the same physical pages (as after a common prompt), and sequence 1 maps the
//           SAME physical page twice in a row (legal: the page is simply read twice)
//   mode 3  as 0, with large-magnitude keys (scores in the hundreds: exp overflows without the max trick)
//   mode 4  every sequence has the full length max_pages * page_size (benchmark)
// Slots past the end of the last page of every sequence and unused physical pages are filled with large garbage, and block-table
// entries past the last used page are -1, so reading beyond a sequence's length is visible in the result or in memcheck.
inline void arena_paged(Case& c, std::mt19937& rng, int mode) {
    const int B = c.B, H = c.H, d = c.d, ps = c.page_size, mp = c.max_pages;
    const int max_len = mp * ps;
    c.seq_lens.assign(B, 0);
    std::vector<int> np(B);
    for (int b = 0; b < B; ++b) {
        int len;
        if (mode == 4) len = max_len;
        else switch (b % 4) {
            case 0: len = max_len; break;                                              // completely full
            case 1: len = 1; break;                                                    // a single token
            case 2: len = std::max(1, (int)(rng() % mp) * ps + 1); break;             // exactly one token on the last page
            default: len = 1 + (int)(rng() % max_len); break;
        }
        len = std::max(1, std::min(len, max_len));
        c.seq_lens[b] = len;
        np[b] = (len + ps - 1) / ps;
    }
    // physical page numbers
    std::vector<int> perm;
    int total = 0;
    for (int b = 0; b < B; ++b) total += np[b];
    c.block_table.assign((size_t)B * mp, -1);
    int shared_n = 0;
    if (mode == 2) { shared_n = 2; for (int b = 0; b < B; ++b) shared_n = std::min(shared_n, np[b]); }
    int used = 0;
    if (mode == 2) {
        // pages 0 .. shared_n-1 are shared; every sequence adds its own pages after them
        used = shared_n;
        for (int b = 0; b < B; ++b) {
            for (int p = 0; p < np[b]; ++p) {
                if (p < shared_n) c.block_table[(size_t)b * mp + p] = p;
                else c.block_table[(size_t)b * mp + p] = used++;
            }
        }
        // sequence 1 (if it has >= 2 pages and room): page 1 maps to the same physical page as page 0
        if (B > 1 && np[1] >= 2) c.block_table[(size_t)1 * mp + 1] = c.block_table[(size_t)1 * mp + 0];
    } else {
        used = total;
    }
    c.num_pages = used + 3;                                  // three spare, never referenced pages
    if (mode != 2) {
        perm.resize(c.num_pages);
        for (int i = 0; i < c.num_pages; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        int k = 0;
        for (int b = 0; b < B; ++b) {
            std::vector<int> mine(perm.begin() + k, perm.begin() + k + np[b]);
            k += np[b];
            if (mode == 1) std::sort(mine.begin(), mine.end(), std::greater<int>());
            for (int p = 0; p < np[b]; ++p) c.block_table[(size_t)b * mp + p] = mine[p];
        }
    }
    // cache contents: uniform values; garbage everywhere that no sequence reads
    const size_t slots = (size_t)c.num_pages * ps;
    c.K_cache.resize(slots * H * d);
    c.V_cache.resize(slots * H * d);
    const float ka = (mode == 3) ? 14.0f : 1.7f;              // uniform [-a, a]: std a / sqrt(3)
    const float va = 1.7f;
    std::vector<char> live(slots, 0);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < c.seq_lens[b]; ++t) live[(size_t)c.block_table[(size_t)b * mp + t / ps] * ps + t % ps] = 1;
    for (size_t sl = 0; sl < slots; ++sl) {
        float* k = &c.K_cache[sl * H * d];
        float* v = &c.V_cache[sl * H * d];
        if (live[sl]) {
            for (int j = 0; j < H * d; ++j) {
                k[j] = ((rng() >> 8) * (1.0f / 8388608.0f) - 1.0f) * ka;
                v[j] = ((rng() >> 8) * (1.0f / 8388608.0f) - 1.0f) * va;
            }
        } else {
            for (int j = 0; j < H * d; ++j) { k[j] = (mode == 3) ? 40.0f : 25.0f; v[j] = 1000.0f; }
        }
    }
}
inline void gen_paged(Case& c, std::mt19937& r)        { arena_paged(c, r, 0); }
inline void gen_paged_rev(Case& c, std::mt19937& r)    { arena_paged(c, r, 1); }
inline void gen_paged_shared(Case& c, std::mt19937& r) { arena_paged(c, r, 2); }
inline void gen_paged_big(Case& c, std::mt19937& r)    { arena_paged(c, r, 3); }
inline void gen_paged_full(Case& c, std::mt19937& r)   { arena_paged(c, r, 4); }
