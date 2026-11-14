#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct Loader).
struct Loader;
Loader* dl_create(const float* h_data, int num_samples, int sample_floats, int batch);
const float* dl_next(Loader* l);
void dl_destroy(Loader* l);

namespace drv {

// The "consumer": a kernel queued on the default stream after every dl_next. It first spins (it is a long-running training step), THEN
// reads the whole batch and compares it with the judge's own device copy of the dataset. A batch that is overwritten while the
// consumer runs, or that is not fully copied when it starts, shows up as mismatches.
__global__ void consume(const float* batch, const float* ref, long long first_sample, int N, int sf, int B, long long spin_cycles,
                        unsigned* bad) {
    if (spin_cycles > 0) { long long t0 = clock64(); while (clock64() - t0 < spin_cycles) {} }
    long long total = (long long)B * sf;
    unsigned cnt = 0;
    for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < total; e += (long long)gridDim.x * blockDim.x) {
        long long s = (first_sample + e / sf) % N;
        int f = (int)(e % sf);
        if (__float_as_uint(batch[e]) != __float_as_uint(ref[s * sf + f])) ++cnt;
    }
    if (cnt) atomicAdd(bad, cnt);
}

struct Cfg {
    int N, sf, B, calls;
    double spin_us;
    bool pinned_vals_small = true;     // examples: small readable values
    arena::HostBuf<float>* data = nullptr;
    pz::DBuf<float>* ref = nullptr;
    pz::DBuf<unsigned>* bad = nullptr;
    ~Cfg() { delete data; delete ref; delete bad; }
};

static long long spin_cycles(double us) {
    int khz = 0; cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0);
    return (long long)(us * khz / 1000.0);
}

static void prepare(Cfg& c, bool readable) {
    size_t n = (size_t)c.N * c.sf;
    c.data = new arena::HostBuf<float>(n, true);
    for (size_t i = 0; i < n; ++i) {
        size_t s = i / c.sf, f = i % c.sf;
        if (readable) c.data->p[i] = (float)(s * 10 + f);
        else { uint32_t h = (uint32_t)(s + 1) * 2654435761u ^ (uint32_t)(f + 1) * 40503u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; c.data->p[i] = (float)(h >> 8); }
    }
    c.ref = new pz::DBuf<float>(n);
    (cudaMemcpy)(c.ref->ptr(), c.data->p, n * sizeof(float), cudaMemcpyHostToDevice);
    c.bad = new pz::DBuf<unsigned>((size_t)std::max(c.calls, 1));
}

// Issues the whole sequence: create, `calls` x (dl_next + consumer kernel), destroy.
static void play(Cfg& c) {
    (cudaMemset)(c.bad->ptr(), 0, std::max(c.calls, 1) * sizeof(unsigned));
    long long spin = spin_cycles(c.spin_us);
    long long total = (long long)c.B * c.sf;
    int grid = (int)std::min<long long>((total + 255) / 256, 264);
    Loader* l = dl_create(c.data->p, c.N, c.sf, c.B);
    for (int j = 0; j < c.calls; ++j) {
        const float* p = dl_next(l);
        consume<<<std::max(grid, 1), 256>>>(p, c.ref->ptr(), (long long)j * c.B, c.N, c.sf, c.B, spin, c.bad->ptr() + j);
    }
    dl_destroy(l);
}

static void run(const std::string& name, Cfg& c, bool readable, bool heavy = false, bool show = false) {
    prepare(c, readable);
    pz::param("samples", std::to_string(c.N)); pz::param("floats per sample", std::to_string(c.sf));
    pz::param("batch", std::to_string(c.B)); pz::param("dl_next calls", std::to_string(c.calls));
    pz::param("consumer work per batch", std::to_string((int)c.spin_us) + " us");
    if (show) {
        std::string t = "dl_create(dataset of " + std::to_string(c.N) + " samples x " + std::to_string(c.sf) + " floats, batch = " + std::to_string(c.B) + ")  ";
        RefLoader rl{c.data->p, c.N, c.sf, c.B};
        std::vector<float> out((size_t)c.B * c.sf);
        for (int j = 0; j < c.calls; ++j) {
            rl.batch(j, out.data());
            t += "dl_next() -> [";
            for (int i = 0; i < c.B; ++i) { t += (i ? ", " : "") + std::string("["); for (int f = 0; f < c.sf; ++f) t += (f ? "," : "") + std::to_string((int)out[(size_t)i * c.sf + f]); t += "]"; }
            t += "]  ";
        }
        pz::info("operations", t);
    }
    arena::var("batch_bytes", 4.0 * c.B * c.sf); arena::var("calls", c.calls);
    arena::tracked(name, [&] { play(c); });
    std::vector<unsigned> bad = c.bad->host();
    int first = -1; unsigned cnt = 0;
    for (int j = 0; j < c.calls; ++j) if (bad[j]) { first = j; cnt = bad[j]; break; }
    char b[300];
    if (first >= 0) snprintf(b, sizeof b, "batch %d: %u of %lld floats seen by the consumer kernel differ from the expected batch (not fully copied yet, "
                                          "overwritten while in use, or the wrong samples?)", first, cnt, (long long)c.B * c.sf);
    pz::expect_true("every batch intact when the consumer reads it", first < 0,
                    first < 0 ? "all " + std::to_string(c.calls) + " batches matched" : std::string(b));
    if (heavy) arena::bench_wall(name, 4.0 * c.B * c.sf * c.calls, 0, [&] { play(c); }, 5);
}
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    pz::add_test("Example 1", 1, [] {
        Cfg c; c.N = 5; c.sf = 2; c.B = 2; c.calls = 4; c.spin_us = 20;
        run("Example 1", c, true, false, true);
    }, false, true);
    pz::add_test("Example 2", 1, [] {
        Cfg c; c.N = 4; c.sf = 3; c.B = 4; c.calls = 3; c.spin_us = 20;
        run("Example 2", c, true, false, true);
    }, false, true);
    pz::add_test("Wrap-around: 1,000 samples, batch 96 (not a divisor), 4 epochs", 1, [] {
        Cfg c; c.N = 1000; c.sf = 8; c.B = 96; c.calls = 42; c.spin_us = 30;
        run("Wrap-around: 1,000 samples, batch 96 (not a divisor), 4 epochs", c, false);
    });
    pz::add_test("Batch of 1 sample, 1 float per sample", 1, [] {
        Cfg c; c.N = 7; c.sf = 1; c.B = 1; c.calls = 50; c.spin_us = 10;
        run("Batch of 1 sample, 1 float per sample", c, false);
    });
    pz::add_test("Odd sizes: 13 floats per sample, batch 33", 1, [] {
        Cfg c; c.N = 333; c.sf = 13; c.B = 33; c.calls = 30; c.spin_us = 20;
        run("Odd sizes: 13 floats per sample, batch 33", c, false);
    });
    pz::add_test("Batch = the whole dataset (21 samples of 13 floats)", 1, [] {
        Cfg d; d.N = 21; d.sf = 13; d.B = 21; d.calls = 9; d.spin_us = 20;
        run("Batch = the whole dataset (21 samples of 13 floats)", d, false);
    });
    pz::add_test("Slow consumer (400 us per batch): a buffer must not be overwritten while it is in use", 1, [] {
        Cfg c; c.N = 4096; c.sf = 16; c.B = 1024; c.calls = 40; c.spin_us = 400;
        run("Slow consumer (400 us per batch): a buffer must not be overwritten while it is in use", c, false);
    });
    pz::add_test("Fast consumer: 4 MB batches that are read at once (the kernel must wait for the copy)", 1, [] {
        Cfg c; c.N = 300; c.sf = 4096; c.B = 250; c.calls = 30; c.spin_us = 0;
        run("Fast consumer: 4 MB batches that are read at once (the kernel must wait for the copy)", c, false);
    });
    pz::add_test("Create and destroy without a single dl_next", 1, [] {
        Cfg c; c.N = 100; c.sf = 4; c.B = 10; c.calls = 0; c.spin_us = 0;
        run("Create and destroy without a single dl_next", c, false);
    });
    pz::add_test("Exactly one dl_next", 1, [] {
        Cfg d; d.N = 100; d.sf = 4; d.B = 10; d.calls = 1; d.spin_us = 0;
        run("Exactly one dl_next", d, false);
    });
    pz::add_test("A 25 MB dataset, 512-sample batches, 300 calls (2 epochs and a bit)", 1, [] {
        Cfg c; c.N = 100000; c.sf = 64; c.B = 512; c.calls = 300; c.spin_us = 15;
        run("A 25 MB dataset, 512-sample batches, 300 calls (2 epochs and a bit)", c, false);
    });
    pz::add_test("Training run: 256 MB dataset, 2 MB batches, 300 steps of 100 us", 1, [] {
        Cfg c; c.N = 65536; c.sf = 1024; c.B = 512; c.calls = 300; c.spin_us = 100;
        run("Training run: 256 MB dataset, 2 MB batches, 300 steps of 100 us", c, false, true);
    }, true);
    return pz::run_all(argc, argv);
}
