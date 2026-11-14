#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

// Accumulator that lives on the device for the whole run: only the totals ever travel back.
struct Acc {
    double sum;
    unsigned int min_bits, max_bits;     // data is in [0, 1]: for non-negative floats the bit pattern orders like the value
    unsigned int hist[256];
};

__global__ void init_acc(Acc* a) {
    int t = threadIdx.x;
    a->hist[t] = 0;
    if (t == 0) { a->sum = 0; a->min_bits = 0x7F800000u; a->max_bits = 0; }
}

__global__ void stats(const float* x, long long n, Acc* acc) {
    __shared__ unsigned int sh[256];
    __shared__ double ssum[32];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    double s = 0;
    float lo = INFINITY, hi = 0.f;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        float v = x[i];
        s += v;
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
        atomicAdd(&sh[min(255, (int)(v * 256.0f))], 1u);
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, o);
        lo = fminf(lo, __shfl_down_sync(0xffffffffu, lo, o));
        hi = fmaxf(hi, __shfl_down_sync(0xffffffffu, hi, o));
    }
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = s;
    if ((threadIdx.x & 31) == 0) {
        atomicMin(&acc->min_bits, __float_as_uint(lo));
        atomicMax(&acc->max_bits, __float_as_uint(hi));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += ssum[w];
        atomicAdd(&acc->sum, t);
    }
    for (int i = threadIdx.x; i < 256; i += blockDim.x) if (sh[i]) atomicAdd(&acc->hist[i], sh[i]);
}

__global__ void finish(const Acc* a, double* sum, float* mn, float* mx, unsigned int* hist) {
    int t = threadIdx.x;
    hist[t] = a->hist[t];
    if (t == 0) { *sum = a->sum; *mn = __uint_as_float(a->min_bits); *mx = __uint_as_float(a->max_bits); }
}

// Chunked but sequential: ONE stream and ONE 32 MB buffer. Each chunk is uploaded, then reduced, then the next one starts,
// so the copy engine idles during every kernel. Same memory bound, no overlap.
void solve(const float* h_data, long long n, double* h_sum, float* h_min, float* h_max, unsigned int* h_hist) {
    const long long CHUNK = 8LL << 20;      // 8M floats = 32 MB
    cudaStream_t st[1];
    float* buf[1];
    Acc* acc;
    double* d_sum; float* d_min; float* d_max; unsigned int* d_hist;
    cudaMalloc(&acc, sizeof(Acc));
    cudaMalloc(&d_sum, 8); cudaMalloc(&d_min, 4); cudaMalloc(&d_max, 4); cudaMalloc(&d_hist, 1024);
    for (int s = 0; s < 1; ++s) { cudaStreamCreate(&st[s]); cudaMalloc(&buf[s], CHUNK * sizeof(float)); }
    init_acc<<<1, 256>>>(acc);
    cudaDeviceSynchronize();
    long long nchunks = (n + CHUNK - 1) / CHUNK;
    for (long long c = 0; c < nchunks; ++c) {
        int s = 0;
        long long off = c * CHUNK, len = std::min(CHUNK, n - off);
        cudaMemcpy(buf[s], h_data + off, len * sizeof(float), cudaMemcpyHostToDevice);
        stats<<<(int)std::min<long long>((len + 1023) / 1024, 1024), 256, 0, 0>>>(buf[s], len, acc);
        cudaDeviceSynchronize();
    }
    cudaDeviceSynchronize();
    finish<<<1, 256>>>(acc, d_sum, d_min, d_max, d_hist);
    cudaMemcpy(h_sum, d_sum, 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_min, d_min, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_max, d_max, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hist, d_hist, 1024, cudaMemcpyDeviceToHost);
    for (int s = 0; s < 1; ++s) { cudaFree(buf[s]); cudaStreamDestroy(st[s]); }
    cudaFree(acc); cudaFree(d_sum); cudaFree(d_min); cudaFree(d_max); cudaFree(d_hist);
}
