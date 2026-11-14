#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct SMB).
struct SMB;
SMB* smb_create(int rows, int cols);
void smb_add(SMB* m, const int* h_rows, const int* h_cols, const float* h_vals, int n);
void smb_finalize(SMB* m);
int smb_nnz(SMB* m);
void smb_spmv(SMB* m, const float* h_x, float* h_y);
void smb_get_csr(SMB* m, int* h_row_ptr, int* h_col_idx, float* h_vals);
void smb_destroy(SMB* m);

namespace drv {
typedef std::vector<int> VI;
typedef std::vector<float> VF;
struct Op { char t; VI r, c; VF v, x; int enz = 0; VF ey; VI erp, eci; VF eva; };   // A add, F finalize, Z nnz, S spmv, C get_csr

struct Seq {
    int rows, cols;
    std::vector<Op> ops;
    RefSMB ref;
    std::mt19937 g;
    long long total = 0;
    int calls = 0;
    double in_bytes = 0, out_bytes = 0;
    Seq(int r, int c, unsigned seed) : rows(r), cols(c), ref(r, c), g(seed) {}
    float rv(int range = 8) { return (float)((int)(g() % (4 * range + 1)) - 2 * range) / 2.0f; }       // multiples of 1/2
    void add(const VI& r, const VI& c, const VF& v) {
        Op o; o.t = 'A'; o.r = r; o.c = c; o.v = v; ref.add(r.data(), c.data(), v.data(), (int)r.size());
        total += (long long)r.size(); in_bytes += 12.0 * r.size(); ++calls; ops.push_back(std::move(o));
    }
    void add_random(int n, int rmax = -1, int cmax = -1, int range = 8) {
        VI r(n), c(n); VF v(n);
        for (int i = 0; i < n; ++i) { r[i] = (int)(g() % (rmax < 0 ? rows : rmax)); c[i] = (int)(g() % (cmax < 0 ? cols : cmax)); v[i] = rv(range); }
        add(r, c, v);
    }
    void finalize() { Op o; o.t = 'F'; ++calls; ops.push_back(std::move(o)); }
    void nnz() { Op o; o.t = 'Z'; o.enz = ref.nnz(); out_bytes += 4; ++calls; ops.push_back(std::move(o)); }
    void spmv() {
        Op o; o.t = 'S'; o.x.resize(cols); for (auto& x : o.x) x = (float)((int)(g() % 9) - 4);
        o.ey.resize(rows); ref.spmv(o.x.data(), o.ey.data());
        in_bytes += 4.0 * cols; out_bytes += 4.0 * rows; ++calls; ops.push_back(std::move(o));
    }
    void csr() {
        Op o; o.t = 'C'; ref.finalize(); o.erp = ref.rp; o.eci = ref.ci; o.eva = ref.va;
        out_bytes += 4.0 * (o.erp.size() + 2 * o.eci.size()); ++calls; ops.push_back(std::move(o));
    }
};

static std::string play(const Seq& s, bool check) {
    SMB* m = smb_create(s.rows, s.cols);
    std::string err;
    int step = 0;
    for (auto& o : s.ops) {
        ++step;
        char b[400];
        if (o.t == 'A') smb_add(m, o.r.data(), o.c.data(), o.v.data(), (int)o.r.size());
        else if (o.t == 'F') smb_finalize(m);
        else if (o.t == 'Z') {
            int z = smb_nnz(m);
            if (check && err.empty() && z != o.enz) { snprintf(b, sizeof b, "op %d: smb_nnz() = %d, expected %d", step, z, o.enz); err = b; }
        } else if (o.t == 'S') {
            VF y(s.rows + 16, 7777.f);
            smb_spmv(m, o.x.data(), y.data());
            if (check && err.empty()) {
                for (int i = 0; i < s.rows && err.empty(); ++i)
                    if (y[i] != o.ey[i]) { snprintf(b, sizeof b, "op %d (smb_spmv): y[%d] = %.9g, expected %.9g", step, i, y[i], o.ey[i]); err = b; }
                bool canary = true;
                for (int i = 0; i < 16; ++i) canary &= (y[s.rows + i] == 7777.f);
                if (err.empty() && !canary) { snprintf(b, sizeof b, "op %d: smb_spmv wrote past the end of y", step); err = b; }
            }
        } else {
            size_t nz = o.eci.size();
            VI rp(s.rows + 1 + 16, -7), ci(nz + 16, -7); VF va(nz + 16, 7777.f);
            smb_get_csr(m, rp.data(), ci.data(), va.data());
            if (check && err.empty()) {
                for (int i = 0; i <= s.rows && err.empty(); ++i)
                    if (rp[i] != o.erp[i]) { snprintf(b, sizeof b, "op %d (smb_get_csr): row_ptr[%d] = %d, expected %d", step, i, rp[i], o.erp[i]); err = b; }
                for (size_t i = 0; i < nz && err.empty(); ++i)
                    if (ci[i] != o.eci[i] || va[i] != o.eva[i]) {
                        int row = (int)(std::upper_bound(o.erp.begin(), o.erp.end(), (int)i) - o.erp.begin()) - 1;
                        snprintf(b, sizeof b, "op %d (smb_get_csr): entry %zu (row %d): col_idx = %d, vals = %.9g, expected col %d, value %.9g", step, i, row, ci[i], va[i], o.eci[i], o.eva[i]);
                        err = b;
                    }
                bool canary = true;
                for (int i = 0; i < 16; ++i) canary &= (rp[s.rows + 1 + i] == -7 && ci[nz + i] == -7 && va[nz + i] == 7777.f);
                if (err.empty() && !canary) { snprintf(b, sizeof b, "op %d: smb_get_csr wrote past the end of its arrays", step); err = b; }
            }
        }
    }
    smb_destroy(m);
    return err;
}

static void run(const std::string& name, const Seq& s, bool heavy = false, bool show = false) {
    pz::param("matrix", std::to_string(s.rows) + " x " + std::to_string(s.cols)); pz::param("entries added", std::to_string(s.total)); pz::param("calls", std::to_string(s.calls));
    if (show) {
        std::string t = "smb_create(" + std::to_string(s.rows) + ", " + std::to_string(s.cols) + ")  ";
        auto fl = [](const VF& v) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) { char b[32]; snprintf(b, sizeof b, "%g", v[i]); r += (i ? "," : "") + std::string(b); } return r + "]"; };
        auto il = [](const VI& v) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + std::to_string(v[i]); return r + "]"; };
        for (auto& o : s.ops) {
            if (o.t == 'A') t += "add(rows=" + il(o.r) + ", cols=" + il(o.c) + ", vals=" + fl(o.v) + ")  ";
            else if (o.t == 'F') t += "finalize()  ";
            else if (o.t == 'Z') t += "nnz() -> " + std::to_string(o.enz) + "  ";
            else if (o.t == 'S') t += "spmv(x=" + fl(o.x) + ") -> " + fl(o.ey) + "  ";
            else t += "get_csr() -> row_ptr=" + il(o.erp) + " col_idx=" + il(o.eci) + " vals=" + fl(o.eva) + "  ";
        }
        pz::info("operations", t);
    }
    arena::var("total_entries", (double)s.total); arena::var("rows_cols", (double)s.rows + s.cols); arena::var("calls", s.calls + 2);
    arena::var("lg", std::ceil(std::log2((double)s.total + 1))); arena::var("in_bytes", s.in_bytes); arena::var("out_bytes", s.out_bytes);
    std::string err;
    arena::tracked(name, [&] { err = play(s, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every nnz, product and CSR array matched the reference" : err);
    if (heavy) arena::bench_wall(name, s.in_bytes + s.out_bytes, 0, [&] { play(s, false); }, 5);
}
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    pz::add_test("Example 1", 1, [] {
        Seq s(3, 4, 1);
        s.add({0, 1, 0, 2, 0}, {1, 0, 1, 3, 2}, {2, 5, 3, -1, 4});
        s.finalize(); s.nnz();
        { Op o; o.t = 'S'; o.x = {1, 2, 3, 4}; o.ey.resize(3); s.ref.spmv(o.x.data(), o.ey.data()); s.in_bytes += 16; s.out_bytes += 12; ++s.calls; s.ops.push_back(o); }
        s.csr();
        s.add({1, 2}, {0, 0}, {-5, 7});
        s.finalize(); s.nnz();
        { Op o; o.t = 'S'; o.x = {1, 0, 0, 1}; o.ey.resize(3); s.ref.spmv(o.x.data(), o.ey.data()); s.in_bytes += 16; s.out_bytes += 12; ++s.calls; s.ops.push_back(o); }
        s.csr();
        run("Example 1", s, false, true);
    }, false, true);
    pz::add_test("Example 2", 1, [] {
        Seq s(2, 3, 2);
        s.finalize(); s.nnz();
        { Op o; o.t = 'S'; o.x = {1, 2, 3}; o.ey.resize(2); s.ref.spmv(o.x.data(), o.ey.data()); s.in_bytes += 12; s.out_bytes += 8; ++s.calls; s.ops.push_back(o); }
        s.csr();
        s.add({1, 1}, {2, 2}, {4, -4});
        s.finalize(); s.nnz();
        { Op o; o.t = 'S'; o.x = {1, 2, 3}; o.ey.resize(2); s.ref.spmv(o.x.data(), o.ey.data()); s.in_bytes += 12; s.out_bytes += 8; ++s.calls; s.ops.push_back(o); }
        s.csr();
        run("Example 2", s, false, true);
    }, false, true);
    pz::add_test("Duplicates in one batch and across batches; entries that cancel to zero stay", 1, [] {
        Seq s(40, 30, 3);
        for (int b = 0; b < 4; ++b) s.add_random(500, 6, 5, 3);                    // 30 positions hit ~70 times each
        s.finalize(); s.nnz(); s.spmv(); s.csr();
        VI r, c; VF v;
        for (int i = 0; i < 100; ++i) { r.push_back(i % 40); c.push_back((i * 7) % 30); v.push_back(3.5f); r.push_back(i % 40); c.push_back((i * 7) % 30); v.push_back(-3.5f); }
        s.add(r, c, v); s.finalize(); s.nnz(); s.spmv(); s.csr();
        run("Duplicates in one batch and across batches; entries that cancel to zero stay", s);
    });
    pz::add_test("A hot entry: 100,000 adds of the same (row, col)", 1, [] {
        Seq s(10, 10, 4);
        VI r(100000, 7), c(100000, 3); VF v(100000); for (auto& x : v) x = s.rv(4);
        s.add(r, c, v); s.add_random(50);
        s.finalize(); s.nnz(); s.spmv(); s.csr();
        run("A hot entry: 100,000 adds of the same (row, col)", s);
    });
    pz::add_test("Add, finalize, multiply, add more: later batches update old entries and create new ones", 1, [] {
        Seq s(200, 150, 5);
        for (int round = 0; round < 6; ++round) {
            s.add_random(300 + round * 200);
            if (round % 2 == 0) s.add_random(100, 20, 15);                          // a crowded corner
            s.finalize(); s.nnz(); s.spmv();
            if (round % 3 == 2) s.csr();
        }
        run("Add, finalize, multiply, add more: later batches update old entries and create new ones", s);
    });
    pz::add_test("Single row, single column, 1 x 1, empty rows and columns, first and last cell", 1, [] {
        Seq a(1, 500, 6), b(500, 1, 7), c(1, 1, 8), d(300, 300, 9);
        a.add_random(400); a.finalize(); a.nnz(); a.spmv(); a.csr();
        b.add_random(400); b.finalize(); b.nnz(); b.spmv(); b.csr();
        c.add({0, 0, 0}, {0, 0, 0}, {1, 2, 3}); c.finalize(); c.nnz(); c.spmv(); c.csr();
        d.add({0, 299, 299, 0, 150}, {0, 299, 0, 299, 150}, {1, 2, 3, 4, 5}); d.finalize(); d.nnz(); d.spmv(); d.csr();
        d.add({299}, {299}, {-2}); d.finalize(); d.nnz(); d.spmv(); d.csr();
        const_cast<int&>(a.calls) += 0;
        pz::param("matrices", "1 x 500, 500 x 1, 1 x 1, 300 x 300");
        // run the four matrices one after the other inside one tracked region
        std::vector<Seq*> all{&a, &b, &c, &d};
        double tot = 0, inb = 0, outb = 0; int calls = 0; double lgmax = 0;
        for (auto* q : all) { tot += q->total; inb += q->in_bytes; outb += q->out_bytes; calls += q->calls + 2; lgmax = std::max(lgmax, std::ceil(std::log2((double)q->total + 1))); }
        arena::var("total_entries", tot); arena::var("rows_cols", 1200.0); arena::var("calls", calls); arena::var("lg", lgmax * 4);
        arena::var("in_bytes", inb); arena::var("out_bytes", outb);
        std::string err;
        arena::tracked("Single row, single column, 1 x 1, empty rows and columns, first and last cell", [&] { for (auto* q : all) { std::string e = play(*q, true); if (err.empty()) err = e; } });
        pz::expect_true("operation sequence", err.empty(), err.empty() ? "every nnz, product and CSR array matched the reference" : err);
    });
    pz::add_test("Many tiny batches: 120 adds of 1 to 20 entries, then one finalize", 1, [] {
        Seq s(400, 400, 10);
        for (int i = 0; i < 120; ++i) s.add_random(1 + (int)(s.g() % 20));
        s.finalize(); s.nnz(); s.spmv(); s.csr();
        run("Many tiny batches: 120 adds of 1 to 20 entries, then one finalize", s);
    });
    pz::add_test("Keys with 36 bits: 50,000 x 700,000 matrix, entries at the corners and everywhere", 1, [] {
        Seq s(50000, 700000, 11);
        VI r{0, 49999, 49999, 0, 25000, 25000}, c{0, 699999, 0, 699999, 350000, 350000}; VF v{1, 2, 3, 4, 5, 6};
        s.add(r, c, v);
        s.add_random(15000); s.add_random(15000, 300, 700000);
        s.finalize(); s.nnz(); s.spmv(); s.csr();
        run("Keys with 36 bits: 50,000 x 700,000 matrix, entries at the corners and everywhere", s);
    });
    pz::add_test("Finalize twice, finalize with nothing new, spmv twice", 1, [] {
        Seq s(60, 60, 12);
        s.add_random(800); s.finalize(); s.finalize(); s.nnz(); s.spmv(); s.spmv(); s.finalize(); s.csr();
        s.add({}, {}, {}); s.finalize(); s.nnz(); s.csr();
        s.add_random(50); s.finalize(); s.finalize(); s.nnz(); s.spmv(); s.csr();
        run("Finalize twice, finalize with nothing new, spmv twice", s);
    });
    pz::add_test("Random 3,000 x 2,000 matrix: 60,000 entries in 5 batches", 1, [] {
        Seq s(3000, 2000, 13);
        for (int b = 0; b < 5; ++b) s.add_random(12000, -1, -1, 5);
        s.finalize(); s.nnz(); s.spmv(); s.csr();
        run("Random 3,000 x 2,000 matrix: 60,000 entries in 5 batches", s);
    });
    pz::add_test("Assembly: 4.8 million entries in 48 batches of 100,000 with finalizes and products in between", 1, [] {
        Seq s(200000, 200000, 14);
        for (int b = 0; b < 40; ++b) s.add_random(100000, -1, -1, 5);
        s.finalize(); s.nnz(); s.spmv();
        for (int b = 0; b < 8; ++b) s.add_random(100000, 50000, -1, 5);
        s.finalize(); s.nnz(); s.spmv(); s.csr();
        run("Assembly: 4.8 million entries in 48 batches of 100,000 with finalizes and products in between", s, true);
    }, true);
    return pz::run_all(argc, argv);
}
