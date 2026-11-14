#include <cuda_runtime.h>
#include <math.h>

// Naive: run linear attention as the recurrent network it is.  One block of d threads per head; thread b owns column b
// of the d x d state S[a][b] (in registers) and walks over the tokens one after the other:
//   S[a][b] += phi(K[i][a]) V[i][b],   z[a] += phi(K[i][a]),   out[i][b] = sum_a phi(Q[i][a]) S[a][b] / (...)
// Only H blocks exist (and two barriers per token), so the GPU is mostly idle for long sequences.
__device__ __forceinline__ float phi(float x) { return x > 0.f ? x + 1.f : expf(x); }

__global__ void recurrent(const float* Q, const float* K, const float* V, float* O, int S, int d) {
    __shared__ float fq[64], fk[64];
    const size_t base = (size_t)blockIdx.x * S * d;
    const int b = threadIdx.x;
    float st[64], z[64];
    #pragma unroll
    for (int a = 0; a < 64; ++a) { st[a] = 0.f; z[a] = 0.f; }
    for (int i = 0; i < S; ++i) {
        __syncthreads();
        if (b < d) { fq[b] = phi(Q[base + (size_t)i * d + b]); fk[b] = phi(K[base + (size_t)i * d + b]); }
        __syncthreads();
        float v = (b < d) ? V[base + (size_t)i * d + b] : 0.f;
        float num = 0.f, den = 1e-6f;
        #pragma unroll
        for (int a = 0; a < 64; ++a) {
            if (a < d) {
                st[a] += fk[a] * v;
                z[a] += fk[a];
                num += fq[a] * st[a];
                den += fq[a] * z[a];
            }
        }
        if (b < d) O[base + (size_t)i * d + b] = num / den;
    }
}

void solve(const float* Q, const float* K, const float* V, float* output, int H, int S, int d) {
    recurrent<<<H, 64>>>(Q, K, V, output, S, d);
}
