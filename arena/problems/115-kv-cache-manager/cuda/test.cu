#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct KV).
struct KV;
KV* kv_create(int num_pages, int page_size, int heads, int dim);
int kv_append(KV* kv, int seq, const float* h_k, const float* h_v, int tokens);
void kv_free_seq(KV* kv, int seq);
int kv_free_pages(KV* kv);
void kv_attend(KV* kv, int seq, const float* h_q, float* h_out);
void kv_destroy(KV* kv);

namespace drv {
typedef std::vector<float> VF;
struct Op { char t; int seq = 0, tokens = 0, ret = 0; VF k, v, q, eout; bool check = true; };   // A append, F free, Q attend, P free_pages

// One cache (config) + a sequence of operations with the expected results (from the reference, as the sequence is built).
struct Seq {
    int P, ps, H, D;
    std::vector<Op> ops;
    RefKV ref;
    std::mt19937 g;
    int calls = 0, max_tokens = 1;
    double in_bytes = 0, out_bytes = 0, table_bytes = 0;
    Seq(int pages, int page_size, int heads, int dim, unsigned seed) : P(pages), ps(page_size), H(heads), D(dim), ref(pages, page_size, heads, dim), g(seed) {}
    float rnd() { return (float)((int)(g() % 20001) - 10000) / 10000.0f; }
    VF rvec(size_t n, float scale = 1.f) { VF v(n); for (auto& x : v) x = rnd() * scale; return v; }
    int append(int seq, int tokens, float kscale = 1.f, float vscale = 1.f) {
        Op o; o.t = 'A'; o.seq = seq; o.tokens = tokens;
        o.k = rvec((size_t)tokens * H * D, kscale); o.v = rvec((size_t)tokens * H * D, vscale);
        o.ret = ref.append(seq, o.k.data(), o.v.data(), tokens);
        in_bytes += 8.0 * tokens * H * D; table_bytes += 4.0 * RefKV::pages_of(ref.len(seq), ps); max_tokens = std::max(max_tokens, tokens); ++calls;
        int r = o.ret; ops.push_back(std::move(o)); return r;
    }
    void free_seq(int seq) { Op o; o.t = 'F'; o.seq = seq; ref.free_seq(seq); ++calls; ops.push_back(std::move(o)); }
    void free_pages() { Op o; o.t = 'P'; o.ret = ref.free_pages(); ++calls; ops.push_back(std::move(o)); }
    void attend(int seq, float qscale = 1.f, bool check = true) {
        Op o; o.t = 'Q'; o.seq = seq; o.q = rvec((size_t)H * D, qscale); o.check = check; o.tokens = ref.len(seq); o.eout.resize((size_t)H * D);
        if (check) ref.attend(seq, o.q.data(), o.eout.data());
        in_bytes += 4.0 * H * D; out_bytes += 4.0 * H * D; table_bytes += 4.0 * RefKV::pages_of(ref.len(seq), ps); ++calls;
        ops.push_back(std::move(o));
    }
};

static std::string play(const Seq& s, bool check) {
    KV* kv = kv_create(s.P, s.ps, s.H, s.D);
    std::string err;
    int step = 0;
    std::vector<float> out((size_t)s.H * s.D + 16);
    for (auto& o : s.ops) {
        ++step;
        char b[400];
        if (o.t == 'A') {
            int r = kv_append(kv, o.seq, o.k.data(), o.v.data(), o.tokens);
            if (check && err.empty() && r != o.ret) {
                snprintf(b, sizeof b, "op %d: kv_append(seq %d, %d tokens) returned %d, expected %d%s", step, o.seq, o.tokens, r, o.ret,
                         o.ret == 0 ? " (not enough free pages: nothing may change)" : " (there were enough free pages: were freed pages reused?)");
                err = b;
            }
        } else if (o.t == 'F') kv_free_seq(kv, o.seq);
        else if (o.t == 'P') {
            int r = kv_free_pages(kv);
            if (check && err.empty() && r != o.ret) { snprintf(b, sizeof b, "op %d: kv_free_pages() = %d, expected %d", step, r, o.ret); err = b; }
        } else {
            std::fill(out.begin(), out.end(), 7777.0f);
            kv_attend(kv, o.seq, o.q.data(), out.data());
            if (check && err.empty() && o.check) {
                size_t n = (size_t)s.H * s.D;
                for (size_t i = 0; i < n && err.empty(); ++i) {
                    double e = o.eout[i], gv = out[i];
                    if (!(std::fabs(gv - e) <= 1e-4 + 1e-3 * std::fabs(e))) {
                        snprintf(b, sizeof b, "op %d (attend seq %d, %d tokens cached): head %zu dim %zu = %.6g, expected %.6g", step, o.seq, o.tokens, i / s.D, i % s.D, gv, e);
                        err = b;
                    }
                }
                bool canary = true;
                for (int i = 0; i < 16; ++i) canary &= (out[n + i] == 7777.0f);
                if (err.empty() && !canary) { snprintf(b, sizeof b, "op %d: kv_attend wrote past the end of its heads x dim output array", step); err = b; }
            }
        }
    }
    kv_destroy(kv);
    return err;
}

static void run(const std::string& name, const std::vector<Seq*>& seqs, bool heavy = false, bool show = false) {
    double in_b = 0, out_b = 0, tab = 0, pool = 0, tokb = 0; int calls = 0, maxt = 1;
    for (auto* s : seqs) {
        in_b += s->in_bytes; out_b += s->out_bytes; tab += s->table_bytes; calls += s->calls + 2; maxt = std::max(maxt, s->max_tokens);
        pool = std::max(pool, 8.0 * s->P * s->ps * s->H * s->D); tokb = std::max(tokb, 8.0 * s->max_tokens * s->H * s->D);
    }
    pz::param("caches", std::to_string(seqs.size())); pz::param("calls", std::to_string(calls));
    pz::param("pool", std::to_string((long long)pool) + " bytes (K + V)");
    if (show) {
        std::string t;
        for (auto* s : seqs) {
            t += "kv_create(num_pages=" + std::to_string(s->P) + ", page_size=" + std::to_string(s->ps) + ", heads=" + std::to_string(s->H) + ", dim=" + std::to_string(s->D) + ")  ";
            for (auto& o : s->ops) {
                if (o.t == 'A') t += "append(seq " + std::to_string(o.seq) + ", " + std::to_string(o.tokens) + " tokens) -> " + std::to_string(o.ret) + "  ";
                else if (o.t == 'F') t += "free_seq(" + std::to_string(o.seq) + ")  ";
                else if (o.t == 'P') t += "free_pages() -> " + std::to_string(o.ret) + "  ";
                else t += "attend(seq " + std::to_string(o.seq) + ")  ";
            }
        }
        pz::info("operations", t);
    }
    arena::var("pool_bytes", pool); arena::var("in_bytes", in_b); arena::var("out_bytes", out_b); arena::var("table_bytes", tab);
    arena::var("calls", calls); arena::var("caches", (double)seqs.size()); arena::var("tok_bytes", tokb); arena::var("lg", std::ceil(std::log2((double)maxt + 1)));
    std::string err;
    arena::tracked(name, [&] { for (auto* s : seqs) { std::string e = play(*s, true); if (err.empty()) err = e; } });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every append result, page count and attention output matched the reference" : err);
    if (heavy) arena::bench_wall(name, in_b + out_b, 0, [&] { for (auto* s : seqs) play(*s, false); }, 5);
}
static void run1(const std::string& name, Seq& s, bool heavy = false, bool show = false) { run(name, {&s}, heavy, show); }
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    // Example 1 is written by hand: 3 tokens with k = (1,0), (0,1), (1,1) and v = (1,2), (3,4), (5,6), query (1,0): weights
    // proportional to e^0.707, e^0, e^0.707 give exactly the average (3, 4) by symmetry.
    pz::add_test("Example 1", 1, [] {
        Seq s(4, 2, 1, 2, 1);
        { Op o; o.t = 'A'; o.seq = 7; o.tokens = 3; o.k = {1, 0, 0, 1, 1, 1}; o.v = {1, 2, 3, 4, 5, 6};
          o.ret = s.ref.append(7, o.k.data(), o.v.data(), 3); s.in_bytes += 48; s.table_bytes += 8; s.max_tokens = 3; ++s.calls; s.ops.push_back(o); }
        { Op o; o.t = 'Q'; o.seq = 7; o.q = {1, 0}; o.tokens = 3; o.eout.resize(2); s.ref.attend(7, o.q.data(), o.eout.data()); s.in_bytes += 8; s.out_bytes += 8; s.table_bytes += 8; ++s.calls; s.ops.push_back(o); }
        s.free_pages();
        s.append(9, 2);
        s.free_pages();
        s.append(7, 3);          // 6 tokens in total = 3 pages: one more page
        s.free_pages();
        s.append(9, 1);          // no free page left
        s.free_seq(7);
        s.free_pages();
        run1("Example 1", s, false, true);
    }, false, true);
    pz::add_test("Example 2", 1, [] {
        Seq s(2, 2, 1, 1, 2);
        s.append(1, 4); s.append(2, 1); s.free_pages(); s.free_seq(1); s.append(2, 1); s.free_pages(); s.attend(2); s.attend(1); s.attend(99);
        run1("Example 2", s, false, true);
    }, false, true);
    pz::add_test("Interleaved sequences: pages of one sequence are not contiguous", 1, [] {
        Seq s(64, 4, 2, 8, 3);
        for (int r = 0; r < 12; ++r) {
            for (int q = 0; q < 3; ++q) s.append(10 + q, 1 + (r * 3 + q * 5) % 6);
            s.attend(10 + r % 3); if (r % 4 == 3) { s.attend(10); s.attend(11); s.attend(12); }
        }
        s.free_pages();
        run1("Interleaved sequences: pages of one sequence are not contiguous", s);
    });
    pz::add_test("Freed pages are reused: a new sequence must not see the old data", 1, [] {
        Seq s(6, 8, 2, 16, 4);
        s.append(1, 48, 50.f, 50.f);          // fills all 6 pages with large values
        s.attend(1);
        s.free_seq(1); s.free_pages();
        s.append(2, 3);                         // 3 tokens in a page that held 50x data: the other 5 slots hold garbage
        s.attend(2);
        s.append(3, 20); s.attend(3); s.attend(2);
        s.free_seq(2); s.append(2, 5); s.attend(2);       // the id 2 is reused for a brand-new sequence
        s.free_seq(3); s.free_seq(2); s.free_pages();
        s.attend(2); s.attend(3);
        run1("Freed pages are reused: a new sequence must not see the old data", s);
    });
    pz::add_test("A full cache: failed appends change nothing, pages come back after free", 1, [] {
        Seq s(10, 4, 1, 4, 5);
        s.append(1, 17);                        // 5 pages
        s.append(2, 9);                         // 3 pages, 2 free
        s.append(3, 12);                        // needs 3 pages: rejected as a whole
        s.free_pages();
        s.append(3, 8);                         // exactly the 2 free pages
        s.free_pages();
        s.append(1, 3);                         // seq 1 has 17 tokens: 3 more fit in its last page (20)
        s.append(1, 1);                         // the 21st token needs a new page: rejected
        s.attend(1); s.attend(2); s.attend(3);
        s.free_seq(1); s.free_pages(); s.append(2, 13); s.append(4, 5); s.free_pages(); s.attend(2); s.attend(4);
        run1("A full cache: failed appends change nothing, pages come back after free", s);
    });
    pz::add_test("Softmax with huge logits (exp would overflow) and tiny ones", 1, [] {
        Seq s(40, 8, 4, 64, 6);
        s.append(1, 200, 3.f, 1.f); s.attend(1, 200.f); s.attend(1, 0.001f); s.attend(1, 40.f);
        s.append(2, 1, 1.f, 5.f); s.attend(2, 100.f);                   // a single token: the output is its value
        run1("Softmax with huge logits (exp would overflow) and tiny ones", s);
    });
    pz::add_test("Shapes: heads 1/3/8, dim 1/7/33/100/128, page size 1/3/16/64", 1, [] {
        static Seq a(40, 3, 1, 1, 7), b(30, 1, 3, 7, 8), c(12, 16, 8, 33, 9), d(8, 64, 2, 100, 10), e(10, 7, 5, 128, 11);
        for (Seq* s : {&a, &b, &c, &d, &e}) {
            s->ops.clear(); s->ref = RefKV(s->P, s->ps, s->H, s->D); s->calls = 0; s->in_bytes = s->out_bytes = s->table_bytes = 0;
            for (int r = 0; r < 4; ++r) { s->append(1, 5 + r * 3); s->append(2, 2 + r); s->attend(1); s->attend(2); }
            s->free_seq(1); s->append(3, 9); s->attend(3); s->free_pages();
        }
        run("Shapes: heads 1/3/8, dim 1/7/33/100/128, page size 1/3/16/64", {&a, &b, &c, &d, &e});
    });
    pz::add_test("One long sequence: 20,000 tokens appended in chunks of 1 to 4,000", 1, [] {
        Seq s(1400, 16, 2, 64, 12);
        int sizes[] = {1, 7, 100, 4000, 1, 3999, 5000, 2, 6890};
        for (int n : sizes) { s.append(1, n); s.attend(1); }
        s.attend(1, 8.f);
        run1("One long sequence: 20,000 tokens appended in chunks of 1 to 4,000", s);
    });
    pz::add_test("Many sequences with sparse ids, freed in random order", 1, [] {
        Seq s(200, 4, 2, 16, 13);
        std::vector<int> ids;
        for (int i = 0; i < 120; ++i) { int id = 1000003 * (i + 1) % 2000003; ids.push_back(id); s.append(id, 1 + (int)(s.g() % 12)); }
        std::shuffle(ids.begin(), ids.end(), s.g);
        for (int i = 0; i < 120; ++i) {
            s.attend(ids[i]);
            if (i % 2) { s.free_seq(ids[i]); s.append(ids[i], 1 + (int)(s.g() % 9)); s.attend(ids[i]); } else s.free_seq(ids[i]);
            if (i % 10 == 0) s.free_pages();
        }
        s.free_pages();
        run1("Many sequences with sparse ids, freed in random order", s);
    });
    pz::add_test("Fuzz: 300 random operations on 6 sequences in a 60-page cache", 1, [] {
        Seq s(60, 5, 3, 24, 14);
        for (int step = 0; step < 300; ++step) {
            int r = (int)(s.g() % 10), id = (int)(s.g() % 6);
            if (r < 5) s.append(id, 1 + (int)(s.g() % 14)); else if (r < 8) s.attend(id); else if (r < 9) s.free_seq(id); else s.free_pages();
        }
        for (int id = 0; id < 6; ++id) s.attend(id);
        s.free_pages();
        run1("Fuzz: 300 random operations on 6 sequences in a 60-page cache", s);
    });
    pz::add_test("Decoding service: 32 sequences, 1,000 to 2,000 tokens each, 120 decode steps, sequences finishing and restarting", 1, [] {
        Seq s(5200, 16, 8, 64, 15);
        std::vector<int> id(32), len(32);
        int next = 100;
        for (int i = 0; i < 32; ++i) { id[i] = next++; len[i] = 1000 + (int)(s.g() % 1001); s.append(id[i], len[i]); }
        for (int step = 0; step < 120; ++step) {
            for (int i = 0; i < 32; ++i) {
                s.append(id[i], 1); ++len[i];
                s.attend(id[i], 1.f, (step * 32 + i) % 24 == 0);        // every 24th attention is checked against the reference
            }
            if (step % 30 == 29) {                                      // the oldest sequences finish; new ones are prefilled into freed pages
                for (int i = 0; i < 4; ++i) { s.free_seq(id[i]); id[i] = next++; len[i] = 1000 + (int)(s.g() % 1001); s.append(id[i], len[i]); s.attend(id[i], 1.f, true); }
            }
        }
        s.free_pages();
        run1("Decoding service: 32 sequences, 1,000 to 2,000 tokens each, 120 decode steps, sequences finishing and restarting", s, true);
    }, true);
    return pz::run_all(argc, argv);
}
