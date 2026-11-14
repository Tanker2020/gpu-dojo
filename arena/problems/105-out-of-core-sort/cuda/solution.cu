#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <utility>
#include <vector>

// ---- an LSD radix sort of up to 16M uint32 on the device: 8 passes of 4 bits, tiles of 4096 keys ----
#define RS_TILE 4096
#define RS_THREADS 256

__device__ __forceinline__ int rs_digit(uint32_t k, int shift) { return (k >> shift) & 15; }

// hist[d * nblocks + b] = number of keys with digit d in tile b
__global__ void rs_count(const uint32_t* keys, int n, int shift, uint32_t* hist, int nblocks) {
    __shared__ uint32_t c[16];
    if (threadIdx.x < 16) c[threadIdx.x] = 0;
    __syncthreads();
    int base = blockIdx.x * RS_TILE;
    for (int i = base + threadIdx.x; i < min(base + RS_TILE, n); i += RS_THREADS) atomicAdd(&c[rs_digit(keys[i], shift)], 1u);
    __syncthreads();
    if (threadIdx.x < 16) hist[threadIdx.x * nblocks + blockIdx.x] = c[threadIdx.x];
}

// exclusive scan of `len` values in place, ONE block of 1024 threads, each thread owns a contiguous slice
__global__ void rs_scan(uint32_t* a, int len) {
    __shared__ uint32_t sums[1024];
    int per = (len + 1023) / 1024;
    int lo = min(threadIdx.x * per, len), hi = min(lo + per, len);
    uint32_t s = 0;
    for (int i = lo; i < hi; ++i) { uint32_t v = a[i]; a[i] = s; s += v; }
    sums[threadIdx.x] = s;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {                       // Hillis-Steele inclusive scan of the slice sums
        uint32_t v = threadIdx.x >= o ? sums[threadIdx.x - o] : 0;
        __syncthreads();
        sums[threadIdx.x] += v;
        __syncthreads();
    }
    uint32_t add = threadIdx.x ? sums[threadIdx.x - 1] : 0;
    for (int i = lo; i < hi; ++i) a[i] += add;
}

// Stable scatter. Thread t owns 16 consecutive keys of the tile, so (thread, k) order == key order.
__global__ void rs_scatter(const uint32_t* in, uint32_t* out, int n, int shift, const uint32_t* offs, int nblocks) {
    __shared__ uint32_t cnt[16][RS_THREADS];
    int t = threadIdx.x, base = blockIdx.x * RS_TILE + t * 16;
    for (int d = 0; d < 16; ++d) cnt[d][t] = 0;                // bank = t % 32: conflict-free
    uint32_t key[16];
    int rank[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = base + k;
        key[k] = i < n ? in[i] : 0;
        if (i < n) { int d = rs_digit(key[k], shift); rank[k] = cnt[d][t]++; }
    }
    __syncthreads();
    // exclusive scan of every row (digit) across the 256 threads: warp w handles rows w and w + 8
    int w = t >> 5, lane = t & 31;
    for (int r = 0; r < 2; ++r) {
        int d = w + 8 * r;
        uint32_t v[8], s = 0;
        for (int j = 0; j < 8; ++j) { v[j] = cnt[d][lane * 8 + j]; s += v[j]; }
        uint32_t inc = s;
        for (int o = 1; o < 32; o <<= 1) { uint32_t x = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += x; }
        uint32_t run = inc - s;
        for (int j = 0; j < 8; ++j) { cnt[d][lane * 8 + j] = run; run += v[j]; }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = base + k;
        if (i < n) {
            int d = rs_digit(key[k], shift);
            out[offs[d * nblocks + blockIdx.x] + cnt[d][t] + rank[k]] = key[k];
        }
    }
}

// Sorts a[0..len) ascending using tmp[0..len) as the other half of a ping-pong. hist: 16 * ceil(len / 4096) uint32.
static void gpu_sort(uint32_t* a, uint32_t* tmp, int len, uint32_t* hist, cudaStream_t s) {
    int nb = (len + RS_TILE - 1) / RS_TILE;
    uint32_t *src = a, *dst = tmp;
    for (int pass = 0; pass < 8; ++pass) {
        int shift = pass * 4;
        rs_count<<<nb, RS_THREADS, 0, s>>>(src, len, shift, hist, nb);
        rs_scan<<<1, 1024, 0, s>>>(hist, 16 * nb);
        rs_scatter<<<nb, RS_THREADS, 0, s>>>(src, dst, len, shift, hist, nb);
        std::swap(src, dst);
    }                                       // 8 passes: the result is back in `a`
}

// ---- host side ----
// Two passes over PCIe:
//  pass 1: cut the data into 8M-key runs, sort every run on the GPU, store the sorted runs in a pinned scratch buffer;
//  pass 2: choose splitters that cut the SORTED RUNS into segments of exactly 8M keys (multi-sequence selection, binary
//          search on the key value, ties broken by run order), upload the K slices of one segment, sort them on the GPU
//          and write the segment to its final place. Segments are disjoint value ranges, so there is no merge step on the CPU.
static const long long RUN = 8LL << 20;

void solve(uint32_t* h_data, long long n) {
    const int S = 2;                                     // two streams, each with its own 64 MB ping-pong pair
    cudaStream_t st[S];
    uint32_t *a[S], *b[S], *hist[S];
    long long runlen = std::min(RUN, n);
    int nb = (int)((runlen + RS_TILE - 1) / RS_TILE);
    for (int s = 0; s < S; ++s) {
        cudaStreamCreate(&st[s]);
        cudaMalloc(&a[s], runlen * 4);
        cudaMalloc(&b[s], runlen * 4);
        cudaMalloc(&hist[s], 16 * nb * 4);
    }
    long long K = (n + RUN - 1) / RUN;
    if (K == 1) {
        cudaMemcpyAsync(a[0], h_data, n * 4, cudaMemcpyHostToDevice, st[0]);
        gpu_sort(a[0], b[0], (int)n, hist[0], st[0]);
        cudaMemcpyAsync(h_data, a[0], n * 4, cudaMemcpyDeviceToHost, st[0]);
        cudaStreamSynchronize(st[0]);
    } else {
        uint32_t* tmp;                                    // sorted runs live here (pinned, so copies from it are fast)
        cudaMallocHost(&tmp, n * 4);
        for (long long r = 0; r < K; ++r) {               // pass 1
            int s = (int)(r % S);
            long long off = r * RUN, len = std::min(RUN, n - off);
            cudaMemcpyAsync(a[s], h_data + off, len * 4, cudaMemcpyHostToDevice, st[s]);
            gpu_sort(a[s], b[s], (int)len, hist[s], st[s]);
            cudaMemcpyAsync(tmp + off, a[s], len * 4, cudaMemcpyDeviceToHost, st[s]);
        }
        for (int s = 0; s < S; ++s) cudaStreamSynchronize(st[s]);
        // splitters: cut[j][r] = start of segment j inside run r  (segment j = ranks [j*RUN, (j+1)*RUN))
        long long nseg = K;
        std::vector<std::vector<long long>> cut(nseg + 1, std::vector<long long>(K));
        auto rl = [&](long long r) { return std::min(RUN, n - r * RUN); };
        for (long long r = 0; r < K; ++r) { cut[0][r] = 0; cut[nseg][r] = rl(r); }
        for (long long j = 1; j < nseg; ++j) {
            long long target = j * RUN;                   // number of keys that must lie before the cut
            uint64_t lo = 0, hi = 0xFFFFFFFFull;          // smallest v with count(<= v) >= target
            while (lo < hi) {
                uint64_t mid = (lo + hi) / 2;
                long long c = 0;
                for (long long r = 0; r < K; ++r) c += std::upper_bound(tmp + r * RUN, tmp + r * RUN + rl(r), (uint32_t)mid) - (tmp + r * RUN);
                if (c >= target) hi = mid; else lo = mid + 1;
            }
            uint32_t v = (uint32_t)lo;
            long long below = 0;
            for (long long r = 0; r < K; ++r) below += std::lower_bound(tmp + r * RUN, tmp + r * RUN + rl(r), v) - (tmp + r * RUN);
            long long need = target - below;              // how many keys equal to v belong before the cut
            for (long long r = 0; r < K; ++r) {
                const uint32_t* p = tmp + r * RUN;
                long long l = std::lower_bound(p, p + rl(r), v) - p, u = std::upper_bound(p, p + rl(r), v) - p;
                long long take = std::min(need, u - l);
                cut[j][r] = l + take;
                need -= take;
            }
        }
        for (long long j = 0; j < nseg; ++j) {            // pass 2
            int s = (int)(j % S);
            long long pos = 0;
            for (long long r = 0; r < K; ++r) {
                long long len = cut[j + 1][r] - cut[j][r];
                if (len) cudaMemcpyAsync(a[s] + pos, tmp + r * RUN + cut[j][r], len * 4, cudaMemcpyHostToDevice, st[s]);
                pos += len;
            }
            gpu_sort(a[s], b[s], (int)pos, hist[s], st[s]);
            cudaMemcpyAsync(h_data + j * RUN, a[s], pos * 4, cudaMemcpyDeviceToHost, st[s]);
        }
        for (int s = 0; s < S; ++s) cudaStreamSynchronize(st[s]);
        cudaFreeHost(tmp);
    }
    for (int s = 0; s < S; ++s) { cudaFree(a[s]); cudaFree(b[s]); cudaFree(hist[s]); cudaStreamDestroy(st[s]); }
}
