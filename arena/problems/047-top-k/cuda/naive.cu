#include <cuda_runtime.h>

// Naive: k rounds of "find the largest element smaller than the previous winner". Each element is packed
// with its index into a 64-bit key (value key in the high half, inverted index in the low half), so the
// winner of a round is a plain 64-bit maximum. Correct, but reads the whole array k times.
__device__ __forceinline__ unsigned to_key(float x) {
    unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void round_kernel(const float* input, int N, unsigned long long* winners, int r) {
    unsigned long long prev = r == 0 ? ~0ull : winners[r - 1];
    unsigned long long best = 0;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        unsigned long long p = ((unsigned long long)to_key(input[i]) << 32) | (unsigned)(0xFFFFFFFFu - (unsigned)i);
        if (p < prev && p > best) best = p;
    }
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long other = __shfl_down_sync(0xffffffffu, best, o);
        if (other > best) best = other;
    }
    if ((threadIdx.x & 31) == 0 && best) atomicMax(&winners[r], best);
}

__global__ void unpack(const unsigned long long* winners, float* values, int* indices, int k) {
    int t = threadIdx.x;
    if (t < k) {
        unsigned long long p = winners[t];
        unsigned key = (unsigned)(p >> 32);
        unsigned u = (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
        values[t] = __uint_as_float(u);
        indices[t] = (int)(0xFFFFFFFFu - (unsigned)(p & 0xFFFFFFFFull));
    }
}

void solve(const float* input, float* values, int* indices, int N, int k) {
    static unsigned long long* winners = nullptr;
    if (!winners) cudaMalloc(&winners, 64 * sizeof(unsigned long long));
    cudaMemset(winners, 0, 64 * sizeof(unsigned long long));
    int blocks = (N + 255) / 256;
    if (blocks > 1024) blocks = 1024;
    for (int r = 0; r < k; ++r) round_kernel<<<blocks, 256>>>(input, N, winners, r);
    unpack<<<1, 64>>>(winners, values, indices, k);
}
