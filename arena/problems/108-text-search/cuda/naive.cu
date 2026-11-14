#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <cstring>

struct Pat { char c[64]; int m; };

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

// Design 1: same kernel, but ONE buffer and strictly sequential: copy a chunk, count it, wait, copy the next.
// The copy engine idles while the kernel runs and the SMs idle while the copy runs.
void solve(const char* h_text, long long n, const char* h_pattern, int m, long long* h_count) {
    *h_count = 0;
    if (n < m) return;
    Pat pat;
    memset(&pat, 0, sizeof pat);
    memcpy(pat.c, h_pattern, m);
    pat.m = m;
    const long long CHUNK = 32LL << 20;
    long long positions = n - m + 1;
    char* buf;
    unsigned long long* d_total;
    cudaMalloc(&d_total, 8);
    cudaMemset(d_total, 0, 8);
    cudaMalloc(&buf, CHUNK + 64);
    for (long long first = 0; first < positions; first += CHUNK) {
        long long npos = std::min(CHUNK, positions - first);
        cudaMemcpy(buf, h_text + first, (size_t)(npos + m - 1), cudaMemcpyHostToDevice);
        count_matches<<<(int)std::min<long long>((npos + 255) / 256, 4096), 256>>>(buf, npos, pat, d_total);
        cudaDeviceSynchronize();
    }
    unsigned long long total;
    cudaMemcpy(&total, d_total, 8, cudaMemcpyDeviceToHost);
    *h_count = (long long)total;
    cudaFree(buf);
    cudaFree(d_total);
}
