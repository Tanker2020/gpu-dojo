#include <cuda_runtime.h>
#include <cstddef>
#include <algorithm>

// A mergeable summary of a set of numbers (Chan et al.): count, mean, M2 = sum of squared deviations from the mean, min, max.
// variance = M2 / count. No sum-of-squares anywhere, so it stays accurate when |mean| >> std.
struct Summ { double n, mean, m2, mn, mx; };

__host__ __device__ inline Summ empty_summ() { return Summ{0, 0, 0, 1e300, -1e300}; }
__host__ __device__ inline Summ merge_summ(const Summ& a, const Summ& b) {
    if (b.n == 0) return a;
    if (a.n == 0) return b;
    double n = a.n + b.n, d = b.mean - a.mean;
    Summ r;
    r.n = n;
    double f = b.n / n;                              // one division
    r.mean = a.mean + d * f;
    r.m2 = a.m2 + b.m2 + d * d * a.n * f;
    r.mn = a.mn < b.mn ? a.mn : b.mn;
    r.mx = a.mx > b.mx ? a.mx : b.mx;
    return r;
}

enum { THREADS = 256, MAX_BLOCKS = 32 };

// Stage 1: every block summarizes a grid-strided slice of the batch. A thread takes up to 4 values at a time, summarizes
// that little group directly (mean of the group, squared deviations from it: no division per value) and merges the group
// into its running summary with Chan's formula (one division per group instead of one per value).
__global__ void batch_partials(const float* x, int n, Summ* part) {
    Summ s = empty_summ();
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 4 * stride) {
        double v[4];
        int c = 0;
        for (int k = 0; k < 4; ++k) { int j = i + k * stride; if (j < n) v[c++] = x[j]; }
        double sum = 0, mn = v[0], mx = v[0];
        for (int k = 0; k < c; ++k) { sum += v[k]; mn = v[k] < mn ? v[k] : mn; mx = v[k] > mx ? v[k] : mx; }
        double gm = sum / c, m2 = 0;
        for (int k = 0; k < c; ++k) m2 += (v[k] - gm) * (v[k] - gm);
        s = merge_summ(s, Summ{(double)c, gm, m2, mn, mx});
    }
    __shared__ Summ sh[THREADS];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int off = THREADS / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] = merge_summ(sh[threadIdx.x], sh[threadIdx.x + off]);
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

// Stage 2 (one thread): batch summary -> ring slot of this push, and into the running total. Nothing leaves the device.
__global__ void batch_finish(const Summ* part, int nparts, Summ* ring, int slot, Summ* total) {
    Summ s = empty_summ();
    for (int i = 0; i < nparts; ++i) s = merge_summ(s, part[i]);
    ring[slot] = s;
    *total = merge_summ(*total, s);
}

__global__ void init_state(Summ* ring, int w, Summ* total) {
    for (int i = threadIdx.x; i < w; i += blockDim.x) ring[i] = empty_summ();
    if (threadIdx.x == 0) *total = empty_summ();
}

// Query: merge the ring (the last `w` pushes) in parallel; out[0] = everything, out[1] = recent window.
__global__ void query_kernel(const Summ* ring, int count, const Summ* total, Summ* out) {
    __shared__ Summ sh[THREADS];
    Summ s = empty_summ();
    for (int i = threadIdx.x; i < count; i += blockDim.x) s = merge_summ(s, ring[i]);
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int off = THREADS / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] = merge_summ(sh[threadIdx.x], sh[threadIdx.x + off]);
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[0] = *total; out[1] = sh[0]; }
}

struct Stats {
    int window;
    long long pushed = 0;
    float* d_in = nullptr; size_t cap = 0;            // staging buffer for the current batch; grows geometrically, never shrinks
    Summ *d_part, *d_ring, *d_total, *d_out;
};

Stats* stats_create(int window) {
    Stats* s = new Stats;
    s->window = window;
    cudaMalloc(&s->d_part, MAX_BLOCKS * sizeof(Summ));
    cudaMalloc(&s->d_ring, (size_t)window * sizeof(Summ));
    cudaMalloc(&s->d_total, sizeof(Summ));
    cudaMalloc(&s->d_out, 2 * sizeof(Summ));
    init_state<<<1, 256>>>(s->d_ring, window, s->d_total);
    return s;
}

void stats_push(Stats* s, const float* h_batch, int n) {
    int slot = (int)(s->pushed % s->window);
    int blocks = 0;
    if (n > 0) {
        if ((size_t)n > s->cap) {                     // geometric growth: O(log max_batch) allocations over the whole run
            size_t ncap = std::max<size_t>({(size_t)n, s->cap * 2, 4096});
            if (s->d_in) cudaFree(s->d_in);
            cudaMalloc(&s->d_in, ncap * sizeof(float));
            s->cap = ncap;
        }
        cudaMemcpyAsync(s->d_in, h_batch, (size_t)n * sizeof(float), cudaMemcpyHostToDevice);   // crosses PCIe once, ever; pageable source: staged, returns without waiting for earlier kernels
        blocks = std::min<int>(MAX_BLOCKS, (n + THREADS * 8 - 1) / (THREADS * 8));
        batch_partials<<<blocks, THREADS>>>(s->d_in, n, s->d_part);
    }
    batch_finish<<<1, 1>>>(s->d_part, blocks, s->d_ring, slot, s->d_total);   // asynchronous: no D2H, no sync here
    s->pushed++;
}

void stats_query(Stats* s, double* all, double* recent) {
    int count = (int)std::min<long long>(s->pushed, s->window);
    query_kernel<<<1, THREADS>>>(s->d_ring, count, s->d_total, s->d_out);
    Summ h[2];
    cudaMemcpy(h, s->d_out, sizeof h, cudaMemcpyDeviceToHost);                  // 80 bytes; this is where the host waits
    Summ* src[2] = {&h[0], &h[1]};
    double* dst[2] = {all, recent};
    for (int k = 0; k < 2; ++k) {
        const Summ& m = *src[k];
        dst[k][0] = m.n;
        dst[k][1] = m.n ? m.mean : 0;
        dst[k][2] = m.n ? m.m2 / m.n : 0;
        dst[k][3] = m.n ? m.mn : 0;
        dst[k][4] = m.n ? m.mx : 0;
    }
}

void stats_destroy(Stats* s) {
    if (!s) return;
    cudaFree(s->d_part); cudaFree(s->d_ring); cudaFree(s->d_total); cudaFree(s->d_out);
    if (s->d_in) cudaFree(s->d_in);
    delete s;
}
