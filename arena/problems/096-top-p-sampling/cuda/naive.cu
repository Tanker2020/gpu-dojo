#include <cuda_runtime.h>
#include <math.h>

// Bisection on the weight value instead of a radix select: the crossing group has weight t* = the largest t such that the mass of all tokens with
// weight >= t is at least tau.  Binary search over t in [1, 65536] needs 17 full passes over the row (each ending in a block reduction), per target.
#define NT 1024
#define NWARP 32

__device__ __forceinline__ int block_sum(int v, int* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    int s = 0;
    for (int i = 0; i < NWARP; ++i) s += red[i];
    return s;
}
__device__ int mass_ge(const float* __restrict__ row, int V, int t, int* red) {      // sum of the weights >= t
    int s = 0;
    for (int i = threadIdx.x; i < V; i += NT) { int w = (int)row[i]; if (w >= t) s += w; }
    return block_sum(s, red);
}
__device__ int find_group(const float* __restrict__ row, int V, int tau, int* red, int* A_out) {
    int lo = 1, hi = 65536;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (mass_ge(row, V, mid, red) >= tau) lo = mid; else hi = mid - 1;
    }
    *A_out = mass_ge(row, V, lo + 1, red);
    return lo;
}
__device__ int nth_equal(const float* __restrict__ row, int V, int t, int j, int* red, int* res) {
    int base = 0;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (threadIdx.x == 0) *res = 0;
    for (int i0 = 0; i0 < V; i0 += NT) {
        const int i = i0 + threadIdx.x;
        const bool flag = (i < V) && ((int)row[i] == t);
        const unsigned bal = __ballot_sync(0xffffffffu, flag);
        __syncthreads();
        if (lane == 0) red[wid] = __popc(bal);
        __syncthreads();
        int before = 0, total = 0;
        for (int k = 0; k < NWARP; ++k) { if (k < wid) before += red[k]; total += red[k]; }
        const int rank = base + before + __popc(bal & ((2u << lane) - 1u));
        if (flag && rank == j) *res = i;
        base += total;
        if (base >= j) break;
    }
    __syncthreads();
    return *res;
}
__global__ void __launch_bounds__(NT) topp_kernel(const float* __restrict__ w, const float* __restrict__ u, int* __restrict__ tok, int V, float p) {
    __shared__ int red[NWARP];
    __shared__ int res;
    const float* row = w + (size_t)blockIdx.x * V;
    int S = 0;
    for (int i = threadIdx.x; i < V; i += NT) S += (int)row[i];
    S = block_sum(S, red);
    long long t1 = (long long)ceil((double)p * (double)S);
    int tau1 = (int)max(1LL, min(t1, (long long)S));
    int A;
    int t = find_group(row, V, tau1, red, &A);
    const int j1 = (tau1 - A + t - 1) / t;
    const long long Nm = (long long)A + (long long)j1 * t;
    const int tau2 = (int)floor((double)u[blockIdx.x] * (double)Nm) + 1;
    t = find_group(row, V, tau2, red, &A);
    const int j2 = (tau2 - A + t - 1) / t;
    const int idx = nth_equal(row, V, t, j2, red, &res);
    if (threadIdx.x == 0) tok[blockIdx.x] = idx;
}
void solve(const float* w, const float* u, int* tok, int B, int V, float p) {
    topp_kernel<<<B, NT>>>(w, u, tok, V, p);
}
