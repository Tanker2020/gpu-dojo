#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

void solve(const uint32_t* h_in, uint32_t* h_out, long long n, int rounds);

// GPU oracle for the big test (the same mixing function, checked against the CPU reference on small inputs).
__global__ void oracle_cmp(const uint32_t* in, const uint32_t* got, long long n, int rounds, unsigned long long* bad,
                           long long* first) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        uint32_t x = in[i];
        for (int r = 0; r < rounds; ++r) { x ^= x >> 16; x *= 0x45d9f3bu; x ^= x >> 13; x += 0x9e3779b9u; }
        if (x != got[i]) { atomicAdd(bad, 1ull); atomicMin((unsigned long long*)first, (unsigned long long)i); }
    }
}

static uint32_t input_at(long long i) {   // splitmix-style
    uint64_t z = (uint64_t)i * 0x9E3779B97F4A7C15ull + 12345;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ (z >> 31)) & 0xFFFFFFFFu);
}

static void run_case(const std::string& name, long long n, int rounds, const std::vector<uint32_t>* lit = nullptr, bool heavy = false) {
    arena::HostBuf<uint32_t> in(n, true), out(n, true);
    for (long long i = 0; i < n; ++i) in.p[i] = lit ? (*lit)[i] : input_at(i);
    memset(out.p, 0x7F, (size_t)n * 4);
    pz::param("n", std::to_string(n)); pz::param("rounds", std::to_string(rounds));
    if (n <= 64) pz::show("h_in", std::vector<uint32_t>(in.p, in.p + n));
    arena::var("n", (double)n); arena::var("bytes", 4.0 * n);
    arena::tracked(name, [&] { solve(in.p, out.p, n, rounds); });
    if (n <= 20000000) {
        std::vector<uint32_t> exp(n);
        reference(in.p, exp.data(), n, rounds);
        std::vector<uint32_t> got(out.p, out.p + n);
        pz::expect_equal("h_out", got, exp);
    } else {   // big test: compare on the GPU, chunk by chunk (the CPU would need minutes)
        const long long CH = 16LL << 20;
        uint32_t *di, *dg; unsigned long long* bad; long long* first;
        cudaMalloc(&di, CH * 4); cudaMalloc(&dg, CH * 4); cudaMalloc(&bad, 8); cudaMalloc(&first, 8);
        unsigned long long zero = 0, big = ~0ull;
        cudaMemcpy(bad, &zero, 8, cudaMemcpyHostToDevice); cudaMemcpy(first, &big, 8, cudaMemcpyHostToDevice);
        for (long long off = 0; off < n; off += CH) {
            long long len = std::min(CH, n - off);
            cudaMemcpy(di, in.p + off, len * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dg, out.p + off, len * 4, cudaMemcpyHostToDevice);
            oracle_cmp<<<2048, 256>>>(di, dg, len, rounds, bad, first);
            cudaDeviceSynchronize();
            // remember the first mismatch in absolute terms
            long long f; cudaMemcpy(&f, first, 8, cudaMemcpyDeviceToHost);
            if (f != -1 && (unsigned long long)f != ~0ull) { f += off; cudaMemcpy(first, &f, 8, cudaMemcpyHostToDevice); break; }
        }
        unsigned long long nb; long long f;
        cudaMemcpy(&nb, bad, 8, cudaMemcpyDeviceToHost); cudaMemcpy(&f, first, 8, cudaMemcpyDeviceToHost);
        cudaFree(di); cudaFree(dg); cudaFree(bad); cudaFree(first);
        std::string msg = nb == 0 ? "all " + std::to_string(n) + " values match (checked on the GPU)"
                                  : "output wrong from index " + std::to_string(f) + " (expected " + std::to_string(mix_rounds(in.p[f], rounds)) +
                                    " but got " + std::to_string(out.p[f]) + "); at least " + std::to_string(nb) + " wrong values";
        pz::record_check("h_out", nb == 0, msg);
    }
    if (heavy) arena::bench_wall(name, 8.0 * n, 0, [&] { solve(in.p, out.p, n, rounds); }, 5);
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    std::vector<uint32_t> e1{0, 1, 2, 3}, e2{4294967295u};
    pz::add_test("Example 1", 1, [=] { run_case("Example 1", 4, 1, &e1); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_case("Example 2", 1, 2, &e2); }, false, true);
    pz::add_test("n = 1,000", 1, [] { run_case("n = 1,000", 1000, 3); });
    pz::add_test("n = 12,345,679 (not a multiple of any chunk size)", 1, [] { run_case("n = 12,345,679 (not a multiple of any chunk size)", 12345679, 5); });
    pz::add_test("n = 8,388,609 (one element past 32 MB)", 1, [] { run_case("n = 8,388,609 (one element past 32 MB)", 8388609, 4); });
    pz::add_test("n = 268,435,456 (1 GiB)", 1, [] { run_case("n = 268,435,456 (1 GiB)", 268435456LL, 96, nullptr, true); }, true);
    return pz::run_all(argc, argv);
}
