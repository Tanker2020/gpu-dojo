#include <cuda_runtime.h>

// Naive: one thread per token. The thread makes k passes over its row of E logits (from global memory), each time picking the
// best expert that was not chosen before. Neighbouring threads read rows E floats apart, so no load of a warp is coalesced,
// and the k * E comparisons per token are all serial.
__global__ void topk_gate(const float* logits, int* indices, float* weights, int T, int E, int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float* l = logits + (size_t)t * E;
    int chosen[8];
    float vals[8];
    for (int r = 0; r < k; ++r) {
        int bi = -1;
        float bv = 0.0f;
        for (int e = 0; e < E; ++e) {
            bool taken = false;
            for (int q = 0; q < r; ++q) taken |= (chosen[q] == e);
            if (taken) continue;
            if (bi < 0 || l[e] > bv) { bi = e; bv = l[e]; }       // strict >: the first (lowest) index wins ties
        }
        chosen[r] = bi;
        vals[r] = bv;
    }
    float sum = 0.0f;
    for (int r = 0; r < k; ++r) sum += expf(vals[r] - vals[0]);
    for (int r = 0; r < k; ++r) {
        indices[(size_t)t * k + r] = chosen[r];
        weights[(size_t)t * k + r] = expf(vals[r] - vals[0]) / sum;
    }
}

void solve(const float* logits, int* indices, float* weights, int T, int E, int k) {
    topk_gate<<<(T + 127) / 128, 128>>>(logits, indices, weights, T, E, k);
}
