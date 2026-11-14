#include <cuda_runtime.h>

#define THREADS 256
#define MAX_BLOCKS 1024

// Alternative: pack (value, index) into ONE 64-bit key whose unsigned order is the answer's order, so a
// single atomicMax per block replaces the second kernel's tree. High word: the float turned into an
// order-preserving unsigned integer. Low word: ~index, so that among equal values the SMALLEST index
// has the LARGEST key. -0.0 is canonicalised to +0.0 first, because as bit patterns the two differ
// although they compare equal as floats.
__device__ __forceinline__ unsigned long long make_key(float v, int idx) {
    if (v == 0.0f) v = 0.0f;                                   // -0.0 -> +0.0
    unsigned int u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);            // order-preserving
    return ((unsigned long long)u << 32) | (unsigned int)(~(unsigned int)idx);
}

__global__ void argmax_atomic(const float* input, unsigned long long* key, int N) {
    unsigned long long best = 0ull;
    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < N; i += stride) {                    // plain scalar loads: key is built per element
        unsigned long long k = make_key(input[i], i);
        if (k > best) best = k;
    }
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long other = __shfl_down_sync(0xffffffffu, best, o);
        if (other > best) best = other;
    }
    if ((threadIdx.x & 31) == 0) atomicMax(key, best);         // 8 warp atomics per block, 8192 in total
}

__global__ void decode(const unsigned long long* key, int* output) {
    output[0] = (int)(~(unsigned int)(key[0] & 0xffffffffull));
}

void solve(const float* input, int* output, int N) {
    static unsigned long long* key = nullptr;
    if (!key) cudaMalloc(&key, sizeof(unsigned long long));
    int blocks = (N + THREADS * 4 - 1) / (THREADS * 4);
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    if (blocks < 1) blocks = 1;
    cudaMemset(key, 0, sizeof(unsigned long long));
    argmax_atomic<<<blocks, THREADS>>>(input, key, N);
    decode<<<1, 1>>>(key, output);
}
