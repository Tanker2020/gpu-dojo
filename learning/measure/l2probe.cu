// L2 latency investigation (phase V1 review). Chain of dependent loads, one element per 128-byte line. Compares random vs sequential order, ld.cg vs ld.cv, and working set sizes, in 5 rounds each. Output is a table; see docs/MULTILANG_PROGRESS.md.
#include <cstdio>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template<int MODE> __global__ void chase(const unsigned* next, int iters, unsigned* sink, long long* cyc, unsigned long long* ns) {
    unsigned p = 0;
    for (int i = 0; i < iters; ++i) { if (MODE == 0) p = __ldcg(&next[p]); else if (MODE == 1) p = next[p]; else p = __ldcv(&next[p]); }  // warm
    long long c0 = clock64(); unsigned long long t0 = gt();
    for (int i = 0; i < iters; ++i) { if (MODE == 0) p = __ldcg(&next[p]); else if (MODE == 1) p = next[p]; else p = __ldcv(&next[p]); }
    long long c1 = clock64(); unsigned long long t1 = gt();
    *sink = p; *cyc = c1 - c0; *ns = t1 - t0;
}
// chain over `lines` lines (stride 32 uints = 128 B). order: 0 = random cycle, 1 = sequential cycle, 2 = random inside 64KB windows then next window
static std::vector<unsigned> make(size_t lines, int order, unsigned seed) {
    std::vector<unsigned> idx(lines); for (size_t i = 0; i < lines; ++i) idx[i] = i;
    std::mt19937 g(seed);
    if (order == 0) { for (size_t i = lines - 1; i > 0; --i) std::swap(idx[i], idx[g() % i]); }
    else if (order == 2) { size_t w = 512; for (size_t b = 0; b < lines; b += w) { size_t e = std::min(lines, b + w); std::shuffle(idx.begin() + b, idx.begin() + e, g); } }
    std::vector<unsigned> next(lines * 32, 0);
    for (size_t i = 0; i < lines; ++i) next[idx[i] * 32] = idx[(i + 1) % lines] * 32;
    return next;
}
__global__ void burn(float* x, int n) { float v = threadIdx.x; for (int i = 0; i < n; ++i) v = v * 1.0001f + 0.5f; x[blockIdx.x * blockDim.x + threadIdx.x] = v; }
int main() {
    long long* cyc; unsigned long long* ns; unsigned* sink; cudaMallocManaged(&cyc, 8); cudaMallocManaged(&ns, 8); cudaMallocManaged(&sink, 4);
    float* bx; cudaMalloc(&bx, 66 * 1024 * 4 * 4);
    burn<<<66 * 4, 1024>>>(bx, 3000000); cudaDeviceSynchronize();       // wake the GPU to its working clocks
    size_t kbs[] = {64, 1024, 4096, 16384, 32768, 65536, 262144};
    struct Cfg { int order, mode; const char* name; } cfgs[] = {{0, 0, "random ldcg"}, {0, 2, "random ldcv"}, {1, 0, "sequential ldcg"}};
    printf("%-16s %8s | per-round median ns (5 rounds, 7 launches each) | cycles of last round\n", "chain", "KB");
    for (auto& cf : cfgs) for (size_t kb : kbs) {
        size_t lines = kb * 1024 / 128;
        auto h = make(lines, cf.order, 7);
        unsigned* d; cudaMalloc(&d, h.size() * 4); cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        int iters = lines <= 262144 ? (int)std::max<size_t>(100000, lines * 3) : 200000;
        double rn[5], rc = 0;
        for (int round = 0; round < 5; ++round) {
            std::vector<double> ts, cs;
            for (int r = 0; r < 7; ++r) {
                if (cf.mode == 0) chase<0><<<1,1>>>(d, iters, sink, cyc, ns); else chase<2><<<1,1>>>(d, iters, sink, cyc, ns);
                cudaDeviceSynchronize(); ts.push_back((double)*ns / iters); cs.push_back((double)*cyc / iters);
            }
            std::sort(ts.begin(), ts.end()); std::sort(cs.begin(), cs.end()); rn[round] = ts[3]; rc = cs[3];
        }
        printf("%-16s %8zu | %6.1f %6.1f %6.1f %6.1f %6.1f | %6.1f\n", cf.name, kb, rn[0], rn[1], rn[2], rn[3], rn[4], rc);
        fflush(stdout);
        cudaFree(d);
    }
}
