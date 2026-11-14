#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Tensor-core GEMM written one level below WMMA: the PTX instruction mma.sync.m16n8k16 (half x half + float -> float) fed by ldmatrix, with a
// double-buffered cp.async pipeline (STAGES = 2; 3 and 4 stages measured slower, see the editorial).
//   * Block tile 128 x 128, k step 32, 256 threads = 8 warps as 2 (rows) x 4 (cols); each warp owns 64 x 32 of C = 4 x 4 mma tiles of 16 x 8 (64 floats
//     per thread in registers, whose layout is known: thread (g = lane / 4, t = lane % 4) holds C[g][2t], C[g][2t+1], C[g+8][2t], C[g+8][2t+1]).
//   * ldmatrix.x4 loads four 8 x 8 half matrices from shared memory straight into the fragment registers (the .trans form transposes while loading,
//     which gives B in the "column" layout mma wants although B is stored row-major). Shared rows are padded (80 and 272 bytes) so the eight 16-byte
//     rows of every ldmatrix phase hit different banks.
//   * cp.async copies 16 bytes global -> shared without going through registers and without blocking the warp, so the loads of k-tile t+1 overlap the
//     math of tile t. Out-of-range chunks use the zero-fill form (src-size 0). cp.async needs 16-byte aligned sources, i.e. K % 8 == 0 (A) and N % 8 == 0
//     (B); otherwise the same kernel runs with ordinary guarded element copies (VEC = false), which is correct for any M, N, K but slower.
#define BM 128
#define BN 128
#define BK 32
#define STAGES 2
#define A_LD (BK + 8)
#define B_LD (BN + 8)
#define A_STAGE (BM * A_LD)
#define B_STAGE (BK * B_LD)
#define SMEM_BYTES (STAGES * (A_STAGE + B_STAGE) * 2)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool VEC>
__global__ void __launch_bounds__(256) gemm_mma(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_STAGE;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int wm = warp >> 2, wn = warp & 3;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    int numk = (K + BK - 1) / BK;

    auto load_stage = [&](int stage, int kt) {
        __half* as = As + stage * A_STAGE;
        __half* bs = Bs + stage * B_STAGE;
        for (int r = 0; r < 2; ++r) {
            int c = tid + r * 256, m = c >> 2, kc = (c & 3) * 8;
            int gm = row0 + m, gk = kt * BK + kc;
            __half* dst = as + m * A_LD + kc;
            if (VEC) cp_async16(dst, (gm < M && gk < K) ? (const void*)&A[(size_t)gm * K + gk] : (const void*)A, gm < M && gk < K);
            else for (int e = 0; e < 8; ++e) dst[e] = (gm < M && gk + e < K) ? A[(size_t)gm * K + gk + e] : __float2half(0.0f);
        }
        for (int r = 0; r < 2; ++r) {
            int c = tid + r * 256, kk = c >> 4, nc = (c & 15) * 8;
            int gk = kt * BK + kk, gn = col0 + nc;
            __half* dst = bs + kk * B_LD + nc;
            if (VEC) cp_async16(dst, (gk < K && gn < N) ? (const void*)&B[(size_t)gk * N + gn] : (const void*)B, gk < K && gn < N);
            else for (int e = 0; e < 8; ++e) dst[e] = (gk < K && gn + e < N) ? B[(size_t)gk * N + gn + e] : __float2half(0.0f);
        }
    };

    float acc[4][4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < numk) load_stage(s, s);
        cp_async_commit();
    }
    for (int kt = 0; kt < numk; ++kt) {
        cp_async_wait<STAGES - 2>();            // tile kt has arrived (this thread's copies) ...
        __syncthreads();                        // ... for every thread, and everyone is done with the stage that is refilled next
        if (kt + STAGES - 1 < numk) load_stage((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        cp_async_commit();                      // always commit, so the group count is the same for every thread and iteration
        const __half* as = As + (kt % STAGES) * A_STAGE;
        const __half* bs = Bs + (kt % STAGES) * B_STAGE;
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t a[4][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                        as + (wm * 64 + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * A_LD + ks + (lane >> 4) * 8);
#pragma unroll
            for (int p = 0; p < 2; ++p)
                ldsm_x4_trans(b[2 * p][0], b[2 * p][1], b[2 * p + 1][0], b[2 * p + 1][1],
                              bs + (ks + (lane & 7) + ((lane >> 3) & 1) * 8) * B_LD + wn * 32 + p * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma16816(acc[i][j], a[i], b[j][0], b[j][1]);
        }
    }
    cp_async_wait<0>();

    int g = lane >> 2, t = lane & 3;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int h = 0; h < 2; ++h) {
                int row = row0 + wm * 64 + i * 16 + g + h * 8, col = col0 + wn * 32 + j * 8 + t * 2;
                if (row >= M) continue;
                float* dst = &C[(size_t)row * N + col];
                if (col + 1 < N && (N & 1) == 0) *reinterpret_cast<float2*>(dst) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                else {
                    if (col < N) dst[0] = acc[i][j][2 * h];
                    if (col + 1 < N) dst[1] = acc[i][j][2 * h + 1];
                }
            }
}

void solve(const __half* A, const __half* B, float* C, int M, int N, int K) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_mma<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        cudaFuncSetAttribute(gemm_mma<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        configured = true;
    }
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    if ((K & 7) == 0 && (N & 7) == 0) gemm_mma<true><<<grid, 256, SMEM_BYTES>>>(A, B, C, M, N, K);
    else gemm_mma<false><<<grid, 256, SMEM_BYTES>>>(A, B, C, M, N, K);
}
