#include <cuda_runtime.h>
#include <cstddef>
#include <algorithm>
#include <deque>

// Design 1: the batch is uploaded and summarized on the GPU (one block), the 40-byte summary is copied back right away
// and ALL the state lives on the host: a deque of per-batch summaries, merged on the host at query time.
// Correct and within the budget, but every push ends in a device-to-host copy, i.e. a full round trip and a stall, and
// the one-block reduction leaves the rest of the GPU idle on large batches.
struct Summ { double n, mean, m2, mn, mx; };
static Summ empty_summ() { return Summ{0, 0, 0, 1e300, -1e300}; }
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

__global__ void one_block_summary(const float* x, int n, Summ* out) {
    Summ s = Summ{0, 0, 0, 1e300, -1e300};
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        double v = x[i];
        s.n += 1;
        double d = v - s.mean;
        s.mean += d / s.n;
        s.m2 += d * (v - s.mean);
        s.mn = v < s.mn ? v : s.mn;
        s.mx = v > s.mx ? v : s.mx;
    }
    __shared__ Summ sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] = merge_summ(sh[threadIdx.x], sh[threadIdx.x + off]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = sh[0];
}

struct Stats {
    int window;
    std::deque<Summ> recent;           // last `window` batch summaries
    Summ total = empty_summ();
    float* d_in = nullptr; size_t cap = 0;
    Summ* d_out = nullptr;
};

Stats* stats_create(int window) {
    Stats* s = new Stats;
    s->window = window;
    cudaMalloc(&s->d_out, sizeof(Summ));
    return s;
}

void stats_push(Stats* s, const float* h_batch, int n) {
    Summ b = empty_summ();
    if (n > 0) {
        if ((size_t)n > s->cap) {
            size_t ncap = std::max<size_t>({(size_t)n, s->cap * 2, 4096});
            if (s->d_in) cudaFree(s->d_in);
            cudaMalloc(&s->d_in, ncap * sizeof(float));
            s->cap = ncap;
        }
        cudaMemcpy(s->d_in, h_batch, (size_t)n * sizeof(float), cudaMemcpyHostToDevice);
        one_block_summary<<<1, 256>>>(s->d_in, n, s->d_out);
        cudaMemcpy(&b, s->d_out, sizeof(Summ), cudaMemcpyDeviceToHost);        // round trip on every push
    }
    s->total = merge_summ(s->total, b);
    s->recent.push_back(b);
    if ((int)s->recent.size() > s->window) s->recent.pop_front();
}

void stats_query(Stats* s, double* all, double* recent) {
    Summ w = empty_summ();
    for (const Summ& x : s->recent) w = merge_summ(w, x);
    const Summ* src[2] = {&s->total, &w};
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
    cudaFree(s->d_out);
    if (s->d_in) cudaFree(s->d_in);
    delete s;
}
