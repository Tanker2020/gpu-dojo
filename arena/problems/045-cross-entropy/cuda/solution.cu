#include <cuda_runtime.h>
#include <math.h>

#define THREADS 256

// The shape decides the mapping, and both kernels finish with the same trick: the block's rows are summed into
// one partial, and the LAST block to finish (decided by an atomic ticket) adds up the partials and writes the mean.
//   * long rows (C >= 2048): a whole block per row. Every thread keeps an ONLINE (max, sum of exp) state over its
//     share of the row (float4 loads when the row is 16-byte aligned) and the states are merged with shuffles
//     and shared memory: one pass over the row.
//   * short rows: a warp per row, grid-stride over rows. The row is tiny, so a plain two-pass version (max, then
//     sum of exp, the second read hits the L1) is cheaper than merging online states with 5 shuffle rounds per row.
__device__ __forceinline__ void upd(float& m, float& s, float x) {
    if (x > m) { s = s * __expf(m - x) + 1.0f; m = x; }
    else s += __expf(x - m);
}
__device__ __forceinline__ void merge(float& m, float& s, float m2, float s2) {
    if (m2 == -INFINITY) return;                      // the other side saw nothing
    if (m2 > m) { s = s * __expf(m - m2) + s2; m = m2; }
    else s += s2 * __expf(m2 - m);
}

// Called by the block's thread 0 after it stored its partial; returns true in the last block.
__device__ __forceinline__ void publish(float b, float* partials, unsigned int* ticket, bool* s_last) {
    partials[blockIdx.x] = b;
    __threadfence();                                  // the partial is visible before the ticket is taken
    *s_last = atomicAdd(ticket, 1u) == gridDim.x - 1;
}
__device__ __forceinline__ void finish(float* partials, float* s_w, float* out, unsigned int* ticket, int N) {
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float acc = 0.0f;
    for (int i = t; i < gridDim.x; i += THREADS) acc += __ldcg(&partials[i]);   // written by other blocks
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (t == 0) {
        float total = 0.0f;
        for (int w = 0; w < THREADS / 32; ++w) total += s_w[w];
        *out = total / (float)N;
        *ticket = 0;                                  // re-arm for the next call
    }
}

// One block per row.
__global__ void ce_block_row(const float* logits, const int* labels, float* partials, unsigned int* ticket,
                             float* out, int N, int C) {
    __shared__ float s_m[THREADS / 32], s_s[THREADS / 32];
    __shared__ bool s_last;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int row = blockIdx.x;
    const float* x = logits + (size_t)row * C;
    float m = -INFINITY, s = 0.0f;
    if ((C & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = t; i < (C >> 2); i += THREADS) {
            float4 v = x4[i];
            upd(m, s, v.x); upd(m, s, v.y); upd(m, s, v.z); upd(m, s, v.w);
        }
    } else {
        for (int i = t; i < C; i += THREADS) upd(m, s, x[i]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, s, o);
        merge(m, s, m2, s2);
    }
    if (lane == 0) { s_m[warp] = m; s_s[warp] = s; }
    __syncthreads();
    if (t == 0) {
        float M = s_m[0], S = s_s[0];
        for (int w = 1; w < THREADS / 32; ++w) merge(M, S, s_m[w], s_s[w]);
        publish(M + logf(S) - x[labels[row]], partials, ticket, &s_last);
    }
    __syncthreads();
    if (s_last) finish(partials, s_m, out, ticket, N);
}

// One warp per row, each warp loops over rows.
__global__ void ce_warp_rows(const float* logits, const int* labels, float* partials, unsigned int* ticket,
                             float* out, int N, int C) {
    __shared__ float s_w[THREADS / 32];
    __shared__ bool s_last;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int gwarp = blockIdx.x * (THREADS / 32) + warp, nwarps = gridDim.x * (THREADS / 32);
    float acc = 0.0f;                                 // lane 0 accumulates the losses of this warp's rows
    for (int row = gwarp; row < N; row += nwarps) {
        const float* x = logits + (size_t)row * C;
        float m = -INFINITY;
        for (int i = lane; i < C; i += 32) m = fmaxf(m, x[i]);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.0f;
        for (int i = lane; i < C; i += 32) s += __expf(x[i] - m);
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        acc += m + logf(s) - x[labels[row]];
    }
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (t == 0) {
        float b = 0.0f;
        for (int w = 0; w < THREADS / 32; ++w) b += s_w[w];
        publish(b, partials, ticket, &s_last);
    }
    __syncthreads();
    if (s_last) finish(partials, s_w, out, ticket, N);
}

void solve(const float* logits, const int* labels, float* out, int N, int C) {
    static float* partials = nullptr;
    static unsigned int* ticket = nullptr;
    static int cap = 0;
    bool wide = C >= 2048;
    int blocks = wide ? N : (N + 7) / 8;
    if (blocks > 396) blocks = wide ? N : 396;        // (short rows: a fixed grid of 66 SMs x 6 blocks, grid-stride)
    if (!ticket) { cudaMalloc(&ticket, sizeof(unsigned int)); cudaMemset(ticket, 0, sizeof(unsigned int)); }
    if (blocks > cap) {
        if (partials) cudaFree(partials);
        cudaMalloc(&partials, (size_t)blocks * sizeof(float));
        cap = blocks;
    }
    if (wide) ce_block_row<<<blocks, THREADS>>>(logits, labels, partials, ticket, out, N, C);
    else      ce_warp_rows<<<blocks, THREADS>>>(logits, labels, partials, ticket, out, N, C);
}
