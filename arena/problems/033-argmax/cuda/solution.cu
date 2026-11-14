#include <cuda_runtime.h>
#include <climits>

#define THREADS 256
#define MAX_BLOCKS 1024

// (v, i) beats (bv, bi) when the value is larger, or equal with a smaller index.
// This operator is associative and commutative, so any reduction tree gives the same answer.
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

// Reduces (v, i) over the 256 threads of a block. The result is valid in thread 0.
__device__ __forceinline__ void block_argmax(float& v, int& i) {
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, o);
        int oi = __shfl_down_sync(0xffffffffu, i, o);
        if (better(ov, oi, v, i)) { v = ov; i = oi; }
    }
    __shared__ float wv[THREADS / 32];
    __shared__ int wi[THREADS / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { wv[warp] = v; wi[warp] = i; }
    __syncthreads();
    if (warp == 0) {
        v = lane < THREADS / 32 ? wv[lane] : -INFINITY;
        i = lane < THREADS / 32 ? wi[lane] : INT_MAX;
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o);
            int oi = __shfl_down_sync(0xffffffffu, i, o);
            if (better(ov, oi, v, i)) { v = ov; i = oi; }
        }
    }
}

// Pass 1: each block reduces a slice of the input to its best (value, index) pair.
__global__ void argmax_partial(const float* input, float* pval, int* pidx, int N) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N / 4;
    const float4* in4 = reinterpret_cast<const float4*>(input);   // device pointers are 16-byte aligned
    for (int i = tid; i < n4; i += stride) {
        float4 v = in4[i];
        int base = 4 * i;                       // indices only grow inside a thread, so strict > keeps the first tie
        if (v.x > bv) { bv = v.x; bi = base; }
        if (v.y > bv) { bv = v.y; bi = base + 1; }
        if (v.z > bv) { bv = v.z; bi = base + 2; }
        if (v.w > bv) { bv = v.w; bi = base + 3; }
    }
    for (int i = n4 * 4 + tid; i < N; i += stride)
        if (input[i] > bv) { bv = input[i]; bi = i; }
    block_argmax(bv, bi);
    if (threadIdx.x == 0) { pval[blockIdx.x] = bv; pidx[blockIdx.x] = bi; }
}

// Pass 2: one block reduces the (at most 1024) partial pairs.
__global__ void argmax_final(const float* pval, const int* pidx, int* output, int n) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (better(pval[i], pidx[i], bv, bi)) { bv = pval[i]; bi = pidx[i]; }
    block_argmax(bv, bi);
    if (threadIdx.x == 0) output[0] = bi;
}

void solve(const float* input, int* output, int N) {
    static float* pval = nullptr;               // allocated once, reused by every call
    static int* pidx = nullptr;
    if (!pval) { cudaMalloc(&pval, MAX_BLOCKS * sizeof(float)); cudaMalloc(&pidx, MAX_BLOCKS * sizeof(int)); }
    int blocks = (N + THREADS * 4 - 1) / (THREADS * 4);
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    if (blocks < 1) blocks = 1;
    argmax_partial<<<blocks, THREADS>>>(input, pval, pidx, N);
    argmax_final<<<1, THREADS>>>(pval, pidx, output, blocks);
}
