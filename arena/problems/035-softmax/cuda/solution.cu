#include <cuda_runtime.h>

#define THREADS 256
#define MAX_BLOCKS 1024

// A "softmax statistic" is a pair (m, s): m = a maximum seen so far, s = sum of exp(x - m) over the
// values seen. m == -INFINITY with s == 0 means "no data".

// Add one value x to the pair.
__device__ __forceinline__ void ms_add(float& m, float& s, float x) {
    if (x > m) { s = s * expf(m - x) + 1.0f; m = x; }   // when m is -inf, expf(-inf) = 0 and s = 0 -> 1
    else s += expf(x - m);
}

// Merge another pair into this one.
__device__ __forceinline__ void ms_merge(float& m, float& s, float m2, float s2) {
    if (m2 == -INFINITY) return;                        // the other side saw nothing
    if (m == -INFINITY) { m = m2; s = s2; return; }
    float nm = fmaxf(m, m2);
    s = s * expf(m - nm) + s2 * expf(m2 - nm);
    m = nm;
}

// Combine the (m, s) pairs of all 256 threads of a block; the result is valid in thread 0.
__device__ __forceinline__ void block_ms(float& m, float& s) {
    for (int o = 16; o > 0; o >>= 1) {
        float m2 = __shfl_down_sync(0xffffffffu, m, o), s2 = __shfl_down_sync(0xffffffffu, s, o);
        ms_merge(m, s, m2, s2);
    }
    __shared__ float wm[THREADS / 32], ws[THREADS / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { wm[warp] = m; ws[warp] = s; }
    __syncthreads();
    if (warp == 0) {
        m = lane < THREADS / 32 ? wm[lane] : -INFINITY;
        s = lane < THREADS / 32 ? ws[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) {
            float m2 = __shfl_down_sync(0xffffffffu, m, o), s2 = __shfl_down_sync(0xffffffffu, s, o);
            ms_merge(m, s, m2, s2);
        }
    }
}

// Pass 1: every block reduces a slice of the input to one (max, sum) pair. ONE read of the input.
__global__ void softmax_stats(const float* input, float2* partial, int N) {
    float m = -INFINITY, s = 0.0f;
    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N / 4;
    const float4* in4 = reinterpret_cast<const float4*>(input);
    for (int i = tid; i < n4; i += stride) {
        float4 v = in4[i];
        ms_add(m, s, v.x); ms_add(m, s, v.y); ms_add(m, s, v.z); ms_add(m, s, v.w);
    }
    for (int i = n4 * 4 + tid; i < N; i += stride) ms_add(m, s, input[i]);
    block_ms(m, s);
    if (threadIdx.x == 0) partial[blockIdx.x] = make_float2(m, s);
}

// Pass 2: one block merges the (at most 1024) pairs into the global (max, 1 / sum).
__global__ void softmax_combine(const float2* partial, float2* stats, int n) {
    float m = -INFINITY, s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ms_merge(m, s, partial[i].x, partial[i].y);
    block_ms(m, s);
    if (threadIdx.x == 0) stats[0] = make_float2(m, 1.0f / s);
}

// Pass 3: write exp(x - max) / sum. Reads the input a second time, writes the output once.
__global__ void softmax_write(const float* input, float* output, const float2* stats, int N) {
    float m = stats[0].x, inv = stats[0].y;
    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N / 4;
    const float4* in4 = reinterpret_cast<const float4*>(input);
    float4* out4 = reinterpret_cast<float4*>(output);
    for (int i = tid; i < n4; i += stride) {
        float4 v = in4[i], r;
        r.x = expf(v.x - m) * inv; r.y = expf(v.y - m) * inv;
        r.z = expf(v.z - m) * inv; r.w = expf(v.w - m) * inv;
        out4[i] = r;
    }
    for (int i = n4 * 4 + tid; i < N; i += stride) output[i] = expf(input[i] - m) * inv;
}

void solve(const float* input, float* output, int N) {
    static float2* partial = nullptr;                   // allocated once, reused by every call
    static float2* stats = nullptr;
    if (!partial) { cudaMalloc(&partial, MAX_BLOCKS * sizeof(float2)); cudaMalloc(&stats, sizeof(float2)); }
    int blocks = (N + THREADS * 4 - 1) / (THREADS * 4);
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    if (blocks < 1) blocks = 1;
    softmax_stats<<<blocks, THREADS>>>(input, partial, N);
    softmax_combine<<<1, THREADS>>>(partial, stats, blocks);
    softmax_write<<<blocks, THREADS>>>(input, output, stats, N);
}
