#include <cuda_runtime.h>

#define THREADS 256
#define BLOCKS 396          // 66 SMs x 6 blocks: enough to saturate DRAM, few enough that one block can sum the partials

__device__ __forceinline__ float sq(float a, float b) { float d = a - b; return d * d; }

// ONE kernel: grid-stride float4 loop -> block reduction -> partial per block -> the LAST block to finish (decided
// by an atomic ticket) sums the partials and writes sum / N. No second launch, no float atomics, deterministic.
// The last block also resets the ticket, so the counter is zero again for the next call.
__global__ void mse_kernel(const float* pred, const float* target, float* out, float* partials,
                           unsigned int* ticket, int N) {
    __shared__ float s_warp[THREADS / 32];
    __shared__ bool s_last;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int stride = gridDim.x * THREADS;
    int n4 = N >> 2;
    float acc = 0.0f;
    const float4* p4 = reinterpret_cast<const float4*>(pred);
    const float4* t4 = reinterpret_cast<const float4*>(target);
    for (int i = blockIdx.x * THREADS + t; i < n4; i += stride) {
        float4 a = p4[i], b = t4[i];
        acc += sq(a.x, b.x) + sq(a.y, b.y) + sq(a.z, b.z) + sq(a.w, b.w);
    }
    for (int i = (n4 << 2) + blockIdx.x * THREADS + t; i < N; i += stride) acc += sq(pred[i], target[i]);   // tail

    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float w = lane < THREADS / 32 ? s_warp[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) w += __shfl_down_sync(0xffffffffu, w, o);
        if (lane == 0) {
            partials[blockIdx.x] = w;
            __threadfence();                                      // publish the partial before taking the ticket
            s_last = atomicAdd(ticket, 1u) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!s_last) return;
    // Last block: sum the partials (volatile reads: they were written by other blocks).
    float s = 0.0f;
    for (int i = t; i < gridDim.x; i += THREADS) s += __ldcg(&partials[i]);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) s_warp[warp] = s;
    __syncthreads();
    if (t == 0) {
        float total = 0.0f;
        for (int w = 0; w < THREADS / 32; ++w) total += s_warp[w];
        *out = total / (float)N;
        *ticket = 0;
    }
}

void solve(const float* pred, const float* target, float* out, int N) {
    static float* partials = nullptr;
    static unsigned int* ticket = nullptr;
    if (!partials) {
        cudaMalloc(&partials, BLOCKS * sizeof(float));
        cudaMalloc(&ticket, sizeof(unsigned int));
        cudaMemset(ticket, 0, sizeof(unsigned int));              // once; the last block re-arms it
    }
    int blocks = (N / 4 + THREADS - 1) / THREADS;
    if (blocks < 1) blocks = 1;
    if (blocks > BLOCKS) blocks = BLOCKS;
    mse_kernel<<<blocks, THREADS>>>(pred, target, out, partials, ticket, N);
}
