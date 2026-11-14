#include <cuda_runtime.h>
#include <math.h>

// Top-p sampling without sorting.  All weights are integers, so everything can be done on exact integer sums.
//
// The sorted order is (weight descending, index ascending).  The first position whose cumulative mass reaches a target tau lies in the group of
// tokens that share one weight t*: A(t*) = (mass of all tokens with weight > t*) < tau <= A(t*) + t* * (number of tokens with weight t*).  Inside that group
// the tokens are taken in index order, so the crossing token is the j-th one with weight t*, j = ceil((tau - A) / t*).  Finding t* and A is a
// radix SELECT: three passes over the row (6 bits of the weight each, most significant first); a pass builds a histogram of MASS (sum of the
// weights) per digit among the tokens that agree with the digits chosen so far, and picks the highest digit at which the running mass from the top reaches tau.
//   1. tau1 = ceil(p * S)  ->  (t1, A1, j1): the nucleus mass is Nm = A1 + j1 * t1.
//   2. tau2 = floor(u * Nm) + 1  ->  (t2, A2, j2): the answer is the j2-th token (in index order) with weight t2.
// One block per row (256 to 1024 threads depending on V).  Histograms are private per warp (64 bins each) so that atomics collide only inside a warp.
#define NWARP 32

// the block size TH is a template parameter (256, 512 or 1024 threads, chosen from V)
template <int TH> __device__ __forceinline__ int block_sum(int v, int* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    int s = 0;
    for (int i = 0; i < (TH / 32); ++i) s += red[i];
    return s;
}

// returns t* in *t, A in *A (uniform across the block)
template <int TH> __device__ void radix_find(const float* __restrict__ row, int V, int tau, int* hist, int* sh, int* t_out, int* A_out) {
    int prefix = 0, A = 0;
    for (int shift = 12; shift >= 0; shift -= 6) {
        for (int i = threadIdx.x; i < NWARP * 64; i += TH) hist[i] = 0;
        __syncthreads();
        int* mine = hist + (threadIdx.x >> 5) * 64;
        for (int i = threadIdx.x; i < V; i += TH) {
            const int w = (int)row[i];
            if (w > 0 && (w >> (shift + 6)) == prefix) atomicAdd(&mine[(w >> shift) & 63], w);
        }
        __syncthreads();
        if (threadIdx.x < 64) {
            int s = 0;
            for (int k = 0; k < (TH / 32); ++k) s += hist[k * 64 + threadIdx.x];
            sh[threadIdx.x] = s;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int run = A, b = 63;
            for (; b > 0; --b) { if (run + sh[b] >= tau) break; run += sh[b]; }
            sh[64] = b; sh[65] = run;
        }
        __syncthreads();
        prefix = (prefix << 6) | sh[64];
        A = sh[65];
        __syncthreads();
    }
    *t_out = prefix;
    *A_out = A;
}

// index of the j-th (1-based) token of the row whose weight equals t, in index order
template <int TH> __device__ int nth_equal(const float* __restrict__ row, int V, int t, int j, int* red, int* res) {
    int base = 0;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (threadIdx.x == 0) *res = 0;
    for (int i0 = 0; i0 < V; i0 += TH) {
        const int i = i0 + threadIdx.x;
        const bool flag = (i < V) && ((int)row[i] == t);
        const unsigned bal = __ballot_sync(0xffffffffu, flag);
        __syncthreads();
        if (lane == 0) red[wid] = __popc(bal);
        __syncthreads();
        int before = 0, total = 0;
        for (int k = 0; k < (TH / 32); ++k) { if (k < wid) before += red[k]; total += red[k]; }
        const int rank = base + before + __popc(bal & ((2u << lane) - 1u));
        if (flag && rank == j) *res = i;
        base += total;
        if (base >= j) break;
    }
    __syncthreads();
    return *res;
}

template <int TH> __global__ void __launch_bounds__(TH) topp_kernel(const float* __restrict__ w, const float* __restrict__ u, int* __restrict__ tok, int V, float p) {
    __shared__ int hist[NWARP * 64];
    __shared__ int sh[72];
    __shared__ int red[NWARP];
    __shared__ int res;
    const float* row = w + (size_t)blockIdx.x * V;
    int S = 0;
    for (int i = threadIdx.x; i < V; i += TH) S += (int)row[i];
    S = block_sum<TH>(S, red);
    long long t1 = (long long)ceil((double)p * (double)S);
    int tau1 = (int)max(1LL, min(t1, (long long)S));
    int t, A;
    radix_find<TH>(row, V, tau1, hist, sh, &t, &A);
    const int j1 = (tau1 - A + t - 1) / t;
    const long long Nm = (long long)A + (long long)j1 * t;
    const int tau2 = (int)floor((double)u[blockIdx.x] * (double)Nm) + 1;
    radix_find<TH>(row, V, tau2, hist, sh, &t, &A);
    const int j2 = (tau2 - A + t - 1) / t;
    const int idx = nth_equal<TH>(row, V, t, j2, red, &res);
    if (threadIdx.x == 0) tok[blockIdx.x] = idx;
}

void solve(const float* w, const float* u, int* tok, int B, int V, float p) {
    if (V >= 65536) topp_kernel<1024><<<B, 1024>>>(w, u, tok, V, p);
    else if (V >= 16384) topp_kernel<512><<<B, 512>>>(w, u, tok, V, p);
    else topp_kernel<256><<<B, 256>>>(w, u, tok, V, p);
}
