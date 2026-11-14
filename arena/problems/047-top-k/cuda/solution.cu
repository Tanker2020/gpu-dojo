#include <cuda_runtime.h>

#define THREADS 256
#define MAXK 64

// Radix select.  Floats are mapped to 32-bit keys whose unsigned order equals the float order.
// Four rounds decide the threshold key T (the k-th largest) one byte at a time, then one pass gathers
// the k winners, which a single block sorts.
__device__ __forceinline__ unsigned to_key(float x) {
    unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float from_key(unsigned k) {
    unsigned u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __uint_as_float(u);
}

struct State {
    unsigned prefix;       // bytes of T decided so far (the rest are 0)
    unsigned k_rem;        // how many winners remain to be found among keys matching `prefix`
    unsigned n_gt, n_eq;   // collection counters
    unsigned hist[256];
    unsigned cand_key[2 * MAXK];   // [0, MAXK): keys > T   [MAXK, 2*MAXK): keys == T
    int cand_idx[2 * MAXK];
};

__global__ void init_state(State* s, int k) {
    s->hist[threadIdx.x] = 0;
    if (threadIdx.x == 0) { s->prefix = 0; s->k_rem = k; s->n_gt = 0; s->n_eq = 0; }
}

// Histogram of the byte at `shift` among elements whose higher bytes equal those of `prefix`.
// A warp first merges lanes that hit the same bin (__match_any_sync) so skewed data does not serialize
// the shared-memory atomics.
__global__ void histogram(const float* input, int N, State* s, int shift) {
    __shared__ unsigned h[256];
    h[threadIdx.x] = 0;
    __syncthreads();
    unsigned prefix = s->prefix;
    int lane = threadIdx.x & 31;
    int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < N; base += stride) {
        int i = base + threadIdx.x;
        unsigned bin = 256;
        if (i < N) {
            unsigned key = to_key(input[i]);
            if (((unsigned long long)(key ^ prefix) >> (shift + 8)) == 0) bin = (key >> shift) & 255u;
        }
        unsigned peers = __match_any_sync(0xffffffffu, bin);
        if (bin < 256 && lane == __ffs(peers) - 1) atomicAdd(&h[bin], __popc(peers));
    }
    __syncthreads();
    if (h[threadIdx.x]) atomicAdd(&s->hist[threadIdx.x], h[threadIdx.x]);
}

// Walk the histogram from the largest bin down to the bin containing the k_rem-th largest key.
__global__ void select_bin(State* s, int shift) {
    if (threadIdx.x == 0) {
        unsigned cum = 0;
        int b = 255;
        for (; b > 0; --b) {
            if (cum + s->hist[b] >= s->k_rem) break;
            cum += s->hist[b];
        }
        s->prefix |= (unsigned)b << shift;
        s->k_rem -= cum;
    }
    __syncthreads();
    s->hist[threadIdx.x] = 0;
}

__global__ void collect(const float* input, int N, State* s) {
    unsigned T = s->prefix, kr = s->k_rem;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        unsigned key = to_key(input[i]);
        if (key > T) {
            unsigned slot = atomicAdd(&s->n_gt, 1u);
            s->cand_key[slot] = key;
            s->cand_idx[slot] = i;
        } else if (key == T) {
            unsigned e = atomicAdd(&s->n_eq, 1u);
            if (e < kr) { s->cand_key[MAXK + e] = key; s->cand_idx[MAXK + e] = i; }
        }
    }
}

// One block of 64 threads: gather the k winners and sort them (largest key first, ties by index).
__global__ void finish(const State* s, float* values, int* indices, int k) {
    __shared__ unsigned key[MAXK];
    __shared__ int idx[MAXK];
    int t = threadIdx.x;
    unsigned n_gt = s->n_gt;
    if (t < n_gt) { key[t] = s->cand_key[t]; idx[t] = s->cand_idx[t]; }
    else if (t < k) { key[t] = s->cand_key[MAXK + (t - n_gt)]; idx[t] = s->cand_idx[MAXK + (t - n_gt)]; }
    else { key[t] = 0; idx[t] = 0x7fffffff; }
    __syncthreads();
    for (int size = 2; size <= MAXK; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int j = t ^ stride;
            if (j > t) {
                bool up = (t & size) == 0;   // this sub-sequence is sorted "best first"
                bool j_first = key[j] > key[t] || (key[j] == key[t] && idx[j] < idx[t]);
                bool t_first = key[t] > key[j] || (key[t] == key[j] && idx[t] < idx[j]);
                if (up ? j_first : t_first) {
                    unsigned tk = key[t]; key[t] = key[j]; key[j] = tk;
                    int ti = idx[t]; idx[t] = idx[j]; idx[j] = ti;
                }
            }
            __syncthreads();
        }
    }
    if (t < k) { values[t] = from_key(key[t]); indices[t] = idx[t]; }
}

void solve(const float* input, float* values, int* indices, int N, int k) {
    static State* state = nullptr;   // scratch, allocated once
    if (!state) cudaMalloc(&state, sizeof(State));
    int blocks = (N + THREADS - 1) / THREADS;
    if (blocks > 1056) blocks = 1056;   // a few waves over 66 SMs
    init_state<<<1, 256>>>(state, k);
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram<<<blocks, THREADS>>>(input, N, state, shift);
        select_bin<<<1, 256>>>(state, shift);
    }
    collect<<<blocks, THREADS>>>(input, N, state);
    finish<<<1, MAXK>>>(state, values, indices, k);
}
