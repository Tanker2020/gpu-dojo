#include <cuda_runtime.h>
#include <math.h>

// Causal linear attention, chunkwise parallel.  Split every head's sequence into chunks of C = 64 tokens.
//   1. chunk_state: for every chunk c, the contribution  dS_c = sum_{j in c} phi(k_j) v_j^T  (d x d)  and
//                   dz_c = sum_{j in c} phi(k_j).   Fully parallel: grid = (chunks, heads).
//   2. prefix:      exclusive scan over the chunks of dS and dz (the state BEFORE each chunk).  One thread per state
//                   element, the chunks are walked in order.
//   3. chunk_out:   for chunk c: out_i = [ phi(q_i) . S_before + sum_{j<=i in chunk} (phi(q_i).phi(k_j)) v_j ] /
//                                         [ phi(q_i) . z_before + sum_{j<=i in chunk} phi(q_i).phi(k_j) + eps ].
//                   The inter-chunk part is a (64 x d) x (d x d) product with the prefix state, the intra-chunk part
//                   a small causal 64 x 64 "attention" without softmax.  Fully parallel again.
// Work is O(S d^2 + S C d) instead of O(S^2 d), and nothing is sequential except the short scan over S/C chunks.
//
// Thread layout in kernels 1 and 3: 256 threads = 16 x 16 (ty, tx); thread (ty, tx) owns a 4 x 4 patch.
#define C 64
#define LDT 68            // padded stride of the transposed tiles (keeps 128-bit loads aligned, cuts bank conflicts)
#define NT 256

__device__ __forceinline__ float phi(float x) { return x > 0.f ? x + 1.f : expf(x); }

__global__ void __launch_bounds__(NT)
chunk_state(const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ state, int S, int d, int nch) {
    __shared__ __align__(16) float Fk[C * 64];       // phi(K) of the chunk, [token][a], zero padded
    __shared__ __align__(16) float Vs[C * 64];       // V of the chunk, [token][b]
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int c = blockIdx.x, h = blockIdx.y;
    const size_t base = (size_t)h * S * d + (size_t)c * C * d;
    for (int idx = tid; idx < C * 64; idx += NT) {
        int r = idx >> 6, a = idx & 63;
        bool ok = (c * C + r < S) && a < d;              // tokens past the end contribute nothing (not phi(0) = 1!)
        Fk[idx] = ok ? phi(K[base + (size_t)r * d + a]) : 0.f;
        Vs[idx] = ok ? V[base + (size_t)r * d + a] : 0.f;
    }
    __syncthreads();
    float acc[4][4], zz[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    #pragma unroll 4
    for (int t = 0; t < C; ++t) {
        float4 f = *reinterpret_cast<const float4*>(Fk + t * 64 + 4 * ty);
        float4 v = *reinterpret_cast<const float4*>(Vs + t * 64 + 4 * tx);
        float fv[4] = {f.x, f.y, f.z, f.w}, vv[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            zz[i] += fv[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(fv[i], vv[j], acc[i][j]);
        }
    }
    float* st = state + ((size_t)h * nch + c) * ((size_t)d * d + d);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int a = 4 * ty + i;
        if (a < d) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (4 * tx + j < d) st[a * d + 4 * tx + j] = acc[i][j];
            if (tx == 0) st[d * d + a] = zz[i];
        }
    }
}

__global__ void prefix(float* state, int nch, int d, int H) {
    size_t E = (size_t)d * d + d;
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (size_t)H * E) return;
    size_t h = e / E, w = e % E;
    float* p = state + h * nch * E + w;
    float run = 0.f;
    for (int c0 = 0; c0 < nch; c0 += 8) {                // 8 independent loads in flight per step, then the in-order scan
        float v[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = (c0 + u < nch) ? p[(size_t)(c0 + u) * E] : 0.f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (c0 + u < nch) p[(size_t)(c0 + u) * E] = run;       // state before chunk c0 + u
            run += v[u];
        }
    }
}

__global__ void __launch_bounds__(NT)
chunk_out(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
          const float* __restrict__ state, float* __restrict__ O, int S, int d, int nch) {
    extern __shared__ __align__(16) float smem[];
    float* Qt = smem;                  // [a][LDT]  phi(Q) of the chunk, transposed
    float* Kt = Qt + 64 * LDT;         // [a][LDT]  phi(K), later reused for A^T = [j][LDT]
    float* Vs = Kt + 64 * LDT;         // [token][64]
    float* Ps = Vs + C * 64;           // [a][64]   prefix state before this chunk
    float* zs = Ps + 64 * 64;          // [64]      prefix z

    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int c = blockIdx.x, h = blockIdx.y;
    const size_t base = (size_t)h * S * d + (size_t)c * C * d;
    for (int idx = tid; idx < C * d; idx += NT) {
        int r = idx / d, a = idx % d;
        bool ok = c * C + r < S;
        Qt[a * LDT + r] = ok ? phi(Q[base + idx]) : 0.f;
        Kt[a * LDT + r] = ok ? phi(K[base + idx]) : 0.f;
    }
    for (int idx = tid; idx < C * 64; idx += NT) {
        int r = idx >> 6, b = idx & 63;
        Vs[idx] = (c * C + r < S && b < d) ? V[base + (size_t)r * d + b] : 0.f;
    }
    const float* st = state + ((size_t)h * nch + c) * ((size_t)d * d + d);
    for (int idx = tid; idx < 64 * 64; idx += NT) {
        int a = idx >> 6, b = idx & 63;
        Ps[idx] = (a < d && b < d) ? st[a * d + b] : 0.f;
    }
    if (tid < 64) zs[tid] = tid < d ? st[d * d + tid] : 0.f;
    __syncthreads();

    // scores A[i][j] = phi(q_i) . phi(k_j), causal inside the chunk
    float sc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) sc[i][j] = 0.f;
    for (int a = 0; a < d; ++a) {
        float4 q = *reinterpret_cast<const float4*>(Qt + a * LDT + 4 * ty);
        float4 k = *reinterpret_cast<const float4*>(Kt + a * LDT + 4 * tx);
        float qv[4] = {q.x, q.y, q.z, q.w}, kv[4] = {k.x, k.y, k.z, k.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) sc[i][j] = fmaf(qv[i], kv[j], sc[i][j]);
    }
    float den[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float rs = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sc[i][j] = (4 * tx + j <= 4 * ty + i) ? sc[i][j] : 0.f;       // causal: key j <= query i
            rs += sc[i][j];
        }
        for (int a = tx; a < d; a += 16) rs += Qt[a * LDT + 4 * ty + i] * zs[a];   // phi(q_i) . z_before
        rs += __shfl_xor_sync(0xffffffffu, rs, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        rs += __shfl_xor_sync(0xffffffffu, rs, 4);
        rs += __shfl_xor_sync(0xffffffffu, rs, 8);
        den[i] = rs + 1e-6f;
    }
    __syncthreads();                                   // Kt is free: store A^T there
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        *reinterpret_cast<float4*>(Kt + (4 * tx + j) * LDT + 4 * ty) = make_float4(sc[0][j], sc[1][j], sc[2][j], sc[3][j]);
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    for (int a = 0; a < d; ++a) {                      // inter-chunk: phi(Q) * S_before
        float4 q = *reinterpret_cast<const float4*>(Qt + a * LDT + 4 * ty);
        float4 p = *reinterpret_cast<const float4*>(Ps + a * 64 + 4 * tx);
        float qv[4] = {q.x, q.y, q.z, q.w}, pv[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(qv[i], pv[j], acc[i][j]);
    }
    #pragma unroll 4
    for (int t = 0; t < C; ++t) {                      // intra-chunk: A * V
        float4 w = *reinterpret_cast<const float4*>(Kt + t * LDT + 4 * ty);
        float4 v = *reinterpret_cast<const float4*>(Vs + t * 64 + 4 * tx);
        float wv[4] = {w.x, w.y, w.z, w.w}, vv[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(wv[i], vv[j], acc[i][j]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = c * C + 4 * ty + i;
        if (row < S) {
            float inv = 1.f / den[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (4 * tx + j < d) O[(size_t)h * S * d + (size_t)row * d + 4 * tx + j] = acc[i][j] * inv;
        }
    }
}

void solve(const float* Q, const float* K, const float* V, float* output, int H, int S, int d) {
    static float* scratch = nullptr;
    static size_t cap = 0;
    static bool configured = false;
    const int nch = (S + C - 1) / C;
    const size_t E = (size_t)d * d + d;
    size_t need = (size_t)H * nch * E;
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need * sizeof(float));
        cap = need;
    }
    const size_t smem = (size_t)(2 * 64 * LDT + C * 64 + 64 * 64 + 64) * sizeof(float);
    if (!configured) {
        cudaFuncSetAttribute(chunk_out, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        configured = true;
    }
    chunk_state<<<dim3(nch, H), NT>>>(K, V, scratch, S, d, nch);
    prefix<<<(unsigned)((H * E + 255) / 256), 256>>>(scratch, nch, d, H);
    chunk_out<<<dim3(nch, H), NT, smem>>>(Q, K, V, scratch, output, S, d, nch);
}
