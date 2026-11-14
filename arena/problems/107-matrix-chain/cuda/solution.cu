#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>
#include <vector>
#include <algorithm>
#include <functional>

// Register-tiled GEMM: a 64 x 64 output tile per block (256 threads, 4 x 4 outputs each), K consumed 16 at a time.
// C (M x N) = A (M x K) * B (K x N), row-major, any sizes (loads and stores are guarded).
__global__ void __launch_bounds__(256) gemm64(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int K, int N) {
    __shared__ float sa[16][64 + 4], sb[16][64 + 4];     // sa is stored transposed (k-major) so the inner loop reads rows
    int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    int row0 = blockIdx.y * 64, col0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int t = 0; t < K; t += 16) {
        for (int i = threadIdx.x; i < 64 * 16; i += 256) {
            int ar = i >> 4, ak = i & 15;                 // A tile: 64 rows x 16 k
            sa[ak][ar] = (row0 + ar < M && t + ak < K) ? A[(size_t)(row0 + ar) * K + t + ak] : 0.f;
            int bk = i >> 6, bc = i & 63;                 // B tile: 16 k x 64 cols
            sb[bk][bc] = (t + bk < K && col0 + bc < N) ? B[(size_t)(t + bk) * N + col0 + bc] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = sa[q][ty * 4 + i]; b[i] = sb[q][tx * 4 + i]; }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            int r = row0 + ty * 4 + i, c = col0 + tx * 4 + j;
            if (r < M && c < N) C[(size_t)r * N + c] = acc[i][j];
        }
}

// ---- host: dynamic program for the best order, then a memory-aware evaluation of the tree ----
void solve(const float* h_mats, const int* d, int k, float* h_out) {
    if (k == 1) { memcpy(h_out, h_mats, (size_t)d[0] * d[1] * 4); return; }
    std::vector<size_t> off(k + 1, 0);
    for (int i = 0; i < k; ++i) off[i + 1] = off[i] + (size_t)d[i] * d[i + 1];
    // 1. matrix-chain DP: split[i][j] minimizes the number of scalar multiplications
    std::vector<std::vector<long long>> c(k, std::vector<long long>(k, 0));
    std::vector<std::vector<int>> split(k, std::vector<int>(k, 0));
    for (int len = 2; len <= k; ++len)
        for (int i = 0; i + len - 1 < k; ++i) {
            int j = i + len - 1;
            c[i][j] = -1;
            for (int m = i; m < j; ++m) {
                long long v = c[i][m] + c[m + 1][j] + (long long)d[i] * d[m + 1] * d[j + 1];
                if (c[i][j] < 0 || v < c[i][j]) { c[i][j] = v; split[i][j] = m; }
            }
        }
    // 2. device memory needed to evaluate the subtree [i, j] when the larger-footprint child goes first
    auto bytes = [&](int i, int j) { return (long long)d[i] * d[j + 1] * 4; };
    std::vector<std::vector<long long>> need(k, std::vector<long long>(k, 0));
    std::vector<std::vector<char>> left_first(k, std::vector<char>(k, 1));
    for (int len = 1; len <= k; ++len)
        for (int i = 0; i + len - 1 < k; ++i) {
            int j = i + len - 1;
            if (len == 1) { need[i][j] = bytes(i, j); continue; }
            int m = split[i][j];
            long long lf = std::max({need[i][m], bytes(i, m) + need[m + 1][j], bytes(i, m) + bytes(m + 1, j) + bytes(i, j)});
            long long rf = std::max({need[m + 1][j], bytes(m + 1, j) + need[i][m], bytes(i, m) + bytes(m + 1, j) + bytes(i, j)});
            left_first[i][j] = lf <= rf;
            need[i][j] = std::min(lf, rf);
        }
    // 3. evaluate: upload a leaf when it is needed, free operands as soon as the product is done
    std::function<float*(int, int)> eval = [&](int i, int j) -> float* {
        if (i == j) {
            float* p;
            cudaMalloc(&p, bytes(i, j));
            cudaMemcpy(p, h_mats + off[i], bytes(i, j), cudaMemcpyHostToDevice);
            return p;
        }
        int m = split[i][j];
        float *L, *R;
        if (left_first[i][j]) { L = eval(i, m); R = eval(m + 1, j); }
        else { R = eval(m + 1, j); L = eval(i, m); }
        float* res;
        cudaMalloc(&res, bytes(i, j));
        int M = d[i], K = d[m + 1], N = d[j + 1];
        gemm64<<<dim3((N + 63) / 64, (M + 63) / 64), 256>>>(L, R, res, M, K, N);
        cudaFree(L); cudaFree(R);
        return res;
    };
    float* out = eval(0, k - 1);
    cudaMemcpy(h_out, out, bytes(0, k - 1), cudaMemcpyDeviceToHost);
    cudaFree(out);
}
