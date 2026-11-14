// Measures load latency per memory level and __syncthreads() cost on this GPU. Output: one JSON object on stdout.
// Method: one thread follows a chain of dependent loads (each load's result is the next address), so latency
// cannot be hidden. Time is read with clock64() (cycles) and %globaltimer (ns) around the whole chain.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>

__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

enum Kind { SHARED = 0, L1 = 1, L2 = 2, DRAM = 3 };

__global__ void chase(const unsigned* __restrict__ next, int kind, int n, int warm, int iters, unsigned* sink, long long* cyc, unsigned long long* ns) {
    __shared__ unsigned sh[2048];
    unsigned p = 0;
    if (kind == SHARED) { for (int i = 0; i < n; ++i) sh[i] = next[i]; __syncthreads(); }
    // warm-up pass so the level under test already holds the data
    for (int i = 0; i < warm; ++i) {
        if (kind == SHARED) p = sh[p]; else if (kind == L1) p = next[p]; else p = __ldcg(&next[p]);
    }
    long long c0 = clock64(); unsigned long long t0 = gtimer();
    for (int i = 0; i < iters; ++i) {
        if (kind == SHARED) p = sh[p]; else if (kind == L1) p = next[p]; else p = __ldcg(&next[p]);
    }
    long long c1 = clock64(); unsigned long long t1 = gtimer();
    *sink = p; *cyc = c1 - c0; *ns = t1 - t0;
}

__global__ void burn(float* x, int n) { float v = threadIdx.x; for (int i = 0; i < n; ++i) v = v * 1.0001f + 0.5f; x[blockIdx.x * blockDim.x + threadIdx.x] = v; }

__global__ void barrier_loop(int with_barrier, int iters, float* sink, long long* cyc) {
    __shared__ float s[1024];
    int t = threadIdx.x, T = blockDim.x;
    s[t] = t;
    __syncthreads();
    float acc = 0;
    long long c0 = clock64();
    for (int i = 0; i < iters; ++i) {
        s[t] = acc + 1.0f;
        if (with_barrier) __syncthreads();
        acc = s[(t + 1) % T];
        if (with_barrier) __syncthreads();
    }
    long long c1 = clock64();
    if (t == 0) { *cyc = c1 - c0; sink[0] = acc; }
    __syncthreads();
}

static std::vector<unsigned> make_cycle(size_t n, unsigned seed, size_t stride) {  // one random cycle through all n slots (Sattolo); slot i lives at element i*stride
    std::vector<unsigned> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = (unsigned)i;
    std::mt19937 g(seed);
    for (size_t i = n - 1; i > 0; --i) { size_t j = g() % i; std::swap(p[i], p[j]); }
    std::vector<unsigned> next(n * stride, 0);
    for (size_t i = 0; i < n; ++i) next[p[i] * stride] = (unsigned)(p[(i + 1) % n] * stride);
    return next;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main() {
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    int smclk_khz = 0; cudaDeviceGetAttribute(&smclk_khz, cudaDevAttrClockRate, 0);
    struct Lvl { const char* name; int kind; size_t n; int iters; } lv[] = {
        {"shared", SHARED, 2048, 200000}, {"l1", L1, 2048, 200000}, {"l2", L2, 32768, 200000}, {"dram", DRAM, 2u << 20, 200000}};   // n = slots; L2 and DRAM use one slot per 128-byte line (4 MB, 256 MB)
    float* bx; cudaMalloc(&bx, 66 * 4 * 1024 * 4);
    burn<<<66 * 4, 1024>>>(bx, 3000000); cudaDeviceSynchronize();   // bring the GPU to its working clocks before timing anything
    unsigned* sink; long long* cyc; unsigned long long* ns; cudaMallocManaged(&sink, 4); cudaMallocManaged(&cyc, 8); cudaMallocManaged(&ns, 8);
    printf("{\"device\":\"%s\",\"cc\":\"%d.%d\",\"max_threads_per_block\":%d,\"sms\":%d,\"warp_size\":%d,\"l2_bytes\":%d,\"shared_per_block_bytes\":%zu,\"latency\":{",
           prop.name, prop.major, prop.minor, prop.maxThreadsPerBlock, prop.multiProcessorCount, prop.warpSize, prop.l2CacheSize, prop.sharedMemPerBlock);
    for (int li = 0; li < 4; ++li) {
        size_t stride = lv[li].kind >= L2 ? 32 : 1;
        auto next = make_cycle(lv[li].n, 12345 + li, stride);
        unsigned* d; cudaMalloc(&d, next.size() * 4); cudaMemcpy(d, next.data(), next.size() * 4, cudaMemcpyHostToDevice);
        std::vector<double> cs, nss;
        for (int r = 0; r < 9; ++r) {
            chase<<<1, 1>>>(d, lv[li].kind, (int)lv[li].n, (int)std::min<size_t>(lv[li].iters, lv[li].n * 3), lv[li].iters, sink, cyc, ns);
            cudaDeviceSynchronize();
            cs.push_back((double)*cyc / lv[li].iters); nss.push_back((double)*ns / lv[li].iters);
        }
        printf("%s\"%s\":{\"cycles\":%.1f,\"ns\":%.1f,\"working_set_bytes\":%zu,\"chain_loads\":%d,\"runs\":9}", li ? "," : "", lv[li].name, median(cs), median(nss), lv[li].n * (stride > 1 ? 128 : 4), lv[li].iters);
        cudaFree(d);
    }
    printf("},\"barrier\":[");
    float* fs; cudaMallocManaged(&fs, 4);
    int Ts[] = {8, 32, 256};
    for (int ti = 0; ti < 3; ++ti) {
        std::vector<double> with, without;
        for (int r = 0; r < 9; ++r) {
            barrier_loop<<<1, Ts[ti]>>>(1, 20000, fs, cyc); cudaDeviceSynchronize(); with.push_back((double)*cyc / 20000);
            barrier_loop<<<1, Ts[ti]>>>(0, 20000, fs, cyc); cudaDeviceSynchronize(); without.push_back((double)*cyc / 20000);
        }
        double a = median(with), b = median(without);
        printf("%s{\"threads\":%d,\"cycles_per_iteration_with_2_barriers\":%.1f,\"cycles_per_iteration_without\":%.1f,\"cycles_per_barrier\":%.1f}", ti ? "," : "", Ts[ti], a, b, (a - b) / 2);
    }
    printf("]}\n");
    return 0;
}
