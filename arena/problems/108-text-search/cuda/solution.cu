#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <cstring>

struct Pat { char c[64]; int m; };                       // passed by value as a kernel argument: no pattern buffer to manage

// Counts the start positions s in [0, npos) of this chunk where text[s .. s+m) equals the pattern.
// The chunk buffer holds npos + m - 1 bytes: the m - 1 extra bytes are the "halo" that lets matches
// cross the right edge of the chunk. Each start position belongs to exactly ONE chunk (no double counting).
__global__ void count_matches(const char* text, long long npos, Pat pat, unsigned long long* total) {
    unsigned long long local = 0;
    for (long long s = blockIdx.x * (long long)blockDim.x + threadIdx.x; s < npos; s += (long long)gridDim.x * blockDim.x) {
        int j = 0;
        while (j < pat.m && text[s + j] == pat.c[j]) ++j;
        local += (j == pat.m);
    }
    for (int o = 16; o > 0; o >>= 1) local += __shfl_down_sync(0xffffffffu, local, o);
    if ((threadIdx.x & 31) == 0 && local) atomicAdd(total, local);
}

void solve(const char* h_text, long long n, const char* h_pattern, int m, long long* h_count) {
    *h_count = 0;
    if (n < m) return;
    Pat pat;
    memset(&pat, 0, sizeof pat);
    memcpy(pat.c, h_pattern, m);
    pat.m = m;
    const int S = 3;                                     // three streams, each with its own chunk buffer
    const long long CHUNK = 32LL << 20;                  // 32M start positions per chunk
    long long positions = n - m + 1;
    long long nchunks = (positions + CHUNK - 1) / CHUNK;
    cudaStream_t st[S];
    char* buf[S];
    unsigned long long* d_total;
    cudaMalloc(&d_total, 8);
    cudaMemset(d_total, 0, 8);
    for (int s = 0; s < S; ++s) { cudaStreamCreate(&st[s]); cudaMalloc(&buf[s], CHUNK + 64); }
    for (long long c = 0; c < nchunks; ++c) {
        int s = (int)(c % S);
        long long first = c * CHUNK, npos = std::min(CHUNK, positions - first);
        cudaMemcpyAsync(buf[s], h_text + first, (size_t)(npos + m - 1), cudaMemcpyHostToDevice, st[s]);   // chunk + halo
        count_matches<<<(int)std::min<long long>((npos + 255) / 256, 4096), 256, 0, st[s]>>>(buf[s], npos, pat, d_total);
    }
    for (int s = 0; s < S; ++s) cudaStreamSynchronize(st[s]);
    unsigned long long total;
    cudaMemcpy(&total, d_total, 8, cudaMemcpyDeviceToHost);
    *h_count = (long long)total;
    for (int s = 0; s < S; ++s) { cudaFree(buf[s]); cudaStreamDestroy(st[s]); }
    cudaFree(d_total);
}
