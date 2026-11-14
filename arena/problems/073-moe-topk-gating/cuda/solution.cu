#include <cuda_runtime.h>


// One WARP per token (templated on the number of slots per lane, so the registers match E). Lane l holds the logits of experts l, l + 32, l + 64, ... in registers (coalesced loads). The k winners
// are found one by one: every lane takes the best of its own slots, then a butterfly of shuffles finds the best (value, index)
// pair of the warp. The winner's slot is overwritten with -inf and the next round starts. "Better" means: larger value, or
// equal value and smaller index (that is the tie rule). After k rounds all lanes know the k values in descending order,
// so the softmax over the selected logits is a handful of expf calls; lane i < k writes entry i.
__device__ __forceinline__ bool better(float v, int i, float w, int j) { return v > w || (v == w && i < j); }

template <int SLOTS>   // E <= 32 * SLOTS: registers per lane = exactly what E needs
__global__ void topk_gate(const float* __restrict__ logits, int* __restrict__ indices, float* __restrict__ weights, int T, int E, int k) {
    const int lane = threadIdx.x & 31;
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (token >= T) return;                                   // whole warps exit together
    const float* l = logits + (size_t)token * E;
    float v[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) v[s] = (s * 32 + lane < E) ? l[s * 32 + lane] : -INFINITY;

    float vals[8];
    int myidx = 0;
    float mywt = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= k) break;
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            int e = s * 32 + lane;
            if (e < E && better(v[s], e, bv, bi)) { bv = v[s]; bi = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        // remove the winner from its owner's registers
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) if (s * 32 + lane == bi) v[s] = -INFINITY;
        vals[r] = bv;
        if (lane == r) myidx = bi;
    }
    // softmax over the selected logits (the denominator over all E experts cancels in the renormalization)
    float sum = 0.0f;
    float ex[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) { if (r < k) { ex[r] = __expf(vals[r] - vals[0]); sum += ex[r]; } }
    if (lane < k) {
#pragma unroll
        for (int r = 0; r < 8; ++r) if (r == lane) mywt = ex[r] / sum;
        indices[(size_t)token * k + lane] = myidx;
        weights[(size_t)token * k + lane] = mywt;
    }
}

void solve(const float* logits, int* indices, float* weights, int T, int E, int k) {
    long long threads = (long long)T * 32;
    int blocks = (int)((threads + 255) / 256);
    if (E <= 32) topk_gate<1><<<blocks, 256>>>(logits, indices, weights, T, E, k);
    else if (E <= 64) topk_gate<2><<<blocks, 256>>>(logits, indices, weights, T, E, k);
    else if (E <= 128) topk_gate<4><<<blocks, 256>>>(logits, indices, weights, T, E, k);
    else if (E <= 256) topk_gate<8><<<blocks, 256>>>(logits, indices, weights, T, E, k);
    else topk_gate<16><<<blocks, 256>>>(logits, indices, weights, T, E, k);
}
