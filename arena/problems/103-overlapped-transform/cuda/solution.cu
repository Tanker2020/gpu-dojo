#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

__global__ void transform(uint32_t* data, long long n, int rounds) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        uint32_t x = data[i];
        for (int r = 0; r < rounds; ++r) { x ^= x >> 16; x *= 0x45d9f3bu; x ^= x >> 13; x += 0x9e3779b9u; }
        data[i] = x;
    }
}

// Software pipeline: the buffer is cut into chunks; chunk c goes through H2D -> kernel -> D2H on stream c % S.
// Different streams run concurrently, so while chunk c is being computed, chunk c+1 is uploading and chunk c-1
// is downloading (the GPU has one copy engine per direction). The host buffers are pinned, which is what makes
// cudaMemcpyAsync truly asynchronous and fast. Device memory is S small chunk buffers, not the whole array.
void solve(const uint32_t* h_in, uint32_t* h_out, long long n, int rounds) {
    const int S = 4;
    const long long CHUNK = 8LL << 20;                       // 8M elements = 32 MB
    cudaStream_t st[S];
    uint32_t* d[S];
    long long chunk = std::min(CHUNK, n);
    for (int s = 0; s < S; ++s) {
        cudaStreamCreate(&st[s]);
        cudaMalloc(&d[s], (size_t)chunk * sizeof(uint32_t));
    }
    long long nchunks = (n + chunk - 1) / chunk;
    for (long long c = 0; c < nchunks; ++c) {
        int s = (int)(c % S);
        long long off = c * chunk, len = std::min(chunk, n - off);
        cudaMemcpyAsync(d[s], h_in + off, (size_t)len * 4, cudaMemcpyHostToDevice, st[s]);
        int blocks = (int)std::min<long long>((len + 255) / 256, 2048);
        transform<<<blocks, 256, 0, st[s]>>>(d[s], len, rounds);
        cudaMemcpyAsync(h_out + off, d[s], (size_t)len * 4, cudaMemcpyDeviceToHost, st[s]);
    }
    for (int s = 0; s < S; ++s) cudaStreamSynchronize(st[s]);
    for (int s = 0; s < S; ++s) { cudaFree(d[s]); cudaStreamDestroy(st[s]); }
}
