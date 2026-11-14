// p21: histogram of 64 MiB of bytes. One atomic per element in global memory (naive.cu) against the private shared-memory histogram (the reference),
// on uniform bytes, on 90% one value, and on bytes that take only k different values. Also: how many increments are lost without atomics.
#include <cstring>
#include "common.h"
#define histogram histogram_naive
#include NAIVE_FILE
#undef histogram
#include SOLUTION_FILE

__global__ void hist_plain_global(unsigned int* bins, const unsigned char* data, int size) {       // bins[x]++ with no atomic
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += stride) { unsigned char v = data[i]; bins[v] = bins[v] + 1; }
}
__global__ void hist_plain_shared(unsigned int* bins, const unsigned char* data, int size) {       // private copy, but local[x]++ with no atomic
    __shared__ unsigned int local[256];
    int t = threadIdx.x; local[t] = 0; __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + t; i < size; i += stride) { unsigned char v = data[i]; local[v] = local[v] + 1; }
    __syncthreads();
    if (local[t] != 0) atomicAdd(&bins[t], local[t]);
}
__global__ void hist_private_u32(unsigned int* bins, const unsigned char* data, int size) {         // private copy, 4 bytes loaded per thread
    __shared__ unsigned int local[256];
    int t = threadIdx.x; local[t] = 0; __syncthreads();
    const unsigned int* d4 = (const unsigned int*)data;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + t; i < size / 4; i += stride) { unsigned int w = d4[i]; atomicAdd(&local[w & 255], 1u); atomicAdd(&local[(w >> 8) & 255], 1u); atomicAdd(&local[(w >> 16) & 255], 1u); atomicAdd(&local[w >> 24], 1u); }
    __syncthreads();
    if (local[t] != 0) atomicAdd(&bins[t], local[t]);
}

int main() {
    wake_gpu();
    const int n = 1 << 26;
    std::vector<unsigned char> uni(n), skew(n);
    std::vector<std::vector<unsigned char>> ks;
    unsigned s = 21, s2 = 777;
    int kvals[] = {1, 2, 4, 16, 64, 256};
    for (int k : kvals) ks.emplace_back(n);
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u; s2 = s2 * 22695477u + 1u;
        unsigned char v = (s >> 16) & 255; uni[i] = v; skew[i] = ((s2 >> 16) % 10 != 0) ? 77 : v;
        for (int q = 0; q < 6; ++q) ks[q][i] = (unsigned char)(v % kvals[q]);
    }
    unsigned char* d; cudaMalloc(&d, n); unsigned int* bins; cudaMalloc(&bins, 1024);
    int blocks = 512;
    auto expect = [&](const std::vector<unsigned char>& x) { std::vector<unsigned> e(256, 0); for (unsigned char v : x) e[v]++; return e; };
    auto upload = [&](const std::vector<unsigned char>& x) { cudaMemcpy(d, x.data(), n, cudaMemcpyHostToDevice); };
    auto run = [&](auto kernel, int reps) { return time_it([&] { cudaMemsetAsync(bins, 0, 1024); kernel<<<blocks, 256>>>(bins, d, n); }, reps, 15); };
    auto wrong_bins = [&](auto kernel, const std::vector<unsigned>& e, long* counted) {
        cudaMemset(bins, 0, 1024); kernel<<<blocks, 256>>>(bins, d, n); cudaDeviceSynchronize();
        std::vector<unsigned> g(256); cudaMemcpy(g.data(), bins, 1024, cudaMemcpyDeviceToHost);
        long w = 0, tot = 0; for (int b = 0; b < 256; ++b) { w += g[b] != e[b]; tot += g[b]; } *counted = tot; return w; };
    printf("{\"n\":%d,\"peak_gbs\":%.1f,\"inputs\":[", n, peak_gbs());
    struct In { const char* name; const std::vector<unsigned char>* x; };
    In ins[] = {{"uniform", &uni}, {"skewed", &skew}};
    for (int q = 0; q < 2; ++q) {
        upload(*ins[q].x); auto e = expect(*ins[q].x);
        Timing tn = run(histogram_naive, 3), tp = run(histogram, 10), tu = run(hist_private_u32, 10);
        long c1, c2, c3, c4, c5;
        long wn = wrong_bins(histogram_naive, e, &c1), wp = wrong_bins(histogram, e, &c2), wu = wrong_bins(hist_private_u32, e, &c5);
        long wg = wrong_bins(hist_plain_global, e, &c3), ws = wrong_bins(hist_plain_shared, e, &c4);
        printf("%s{\"name\":\"%s\",\"wrong_naive\":%ld,\"wrong_private\":%ld,\"wrong_u32\":%ld,\"plain_global_wrong_bins\":%ld,\"plain_global_counted\":%ld,\"plain_shared_wrong_bins\":%ld,\"plain_shared_counted\":%ld,", q ? "," : "", ins[q].name, wn, wp, wu, wg, c3, ws, c4);
        print_t("naive", tn); print_t("private", tp); print_t("u32", tu, true); printf("}");
    }
    printf("],\"distinct\":[");
    for (int q = 0; q < 6; ++q) {
        upload(ks[q]); auto e = expect(ks[q]);
        Timing tn = run(histogram_naive, 3), tp = run(histogram, 10);
        long c; long wn = wrong_bins(histogram_naive, e, &c), wp = wrong_bins(histogram, e, &c);
        printf("%s{\"k\":%d,\"wrong\":%ld,", q ? "," : "", kvals[q], wn + wp); print_t("naive", tn); print_t("private", tp, true); printf("}");
    }
    printf("]}\n");
    return 0;
}
