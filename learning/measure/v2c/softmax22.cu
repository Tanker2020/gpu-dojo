// p22: (1) softmax of the rows [1,2,3] + s computed WITHOUT subtracting the maximum, and with it, on the GPU, for many shifts s (the values the lesson's picture shows);
//      (2) time of the puzzle's naive kernel, the reference, the reference with __expf, and the reference without the maximum pass (4096 x 4096).
#include <cstring>
#include "common.h"
#define softmax_rows softmax_naive
#include NAIVE_FILE
#undef softmax_rows
#include SOLUTION_FILE

// one thread per row, 3 elements: [exp values, sum, unstable output, stable output]
__global__ void numerics(float* res, const float* in, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= rows) return;
    const float* x = in + 3 * r; float* o = res + 12 * r;
    float e[3], s = 0.f; for (int j = 0; j < 3; ++j) { e[j] = expf(x[j]); s += e[j]; o[j] = e[j]; }
    o[3] = s; for (int j = 0; j < 3; ++j) o[4 + j] = e[j] / s;
    float m = fmaxf(x[0], fmaxf(x[1], x[2])), t = 0.f, f[3]; for (int j = 0; j < 3; ++j) { f[j] = expf(x[j] - m); t += f[j]; }
    o[7] = t; for (int j = 0; j < 3; ++j) o[8 + j] = f[j] / t; o[11] = m;
}
// variants of the reference kernel: fast exp, and no maximum pass
template <bool IS_MAX> __device__ float block_reduce2(float v, float* scratch) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) { float other = __shfl_xor_sync(0xffffffff, v, offset); v = IS_MAX ? fmaxf(v, other) : v + other; }
    __syncthreads(); if (lane == 0) scratch[warp] = v; __syncthreads();
    float r = scratch[0]; for (int w = 1; w < 8; ++w) r = IS_MAX ? fmaxf(r, scratch[w]) : r + scratch[w]; return r;
}
template <bool FAST, bool MAXPASS> __global__ void softmax_variant(float* out, const float* in, int rows, int cols) {
    __shared__ float scratch[8];
    const float* x = in + (size_t)blockIdx.x * cols; float* y = out + (size_t)blockIdx.x * cols; int t = threadIdx.x;
    float m = 0.f;
    if (MAXPASS) { m = -INFINITY; for (int j = t; j < cols; j += blockDim.x) m = fmaxf(m, x[j]); m = block_reduce2<true>(m, scratch); }
    float s = 0.0f;
    for (int j = t; j < cols; j += blockDim.x) { float e = FAST ? __expf(x[j] - m) : expf(x[j] - m); y[j] = e; s += e; }
    s = block_reduce2<false>(s, scratch);
    float inv = 1.0f / s; for (int j = t; j < cols; j += blockDim.x) y[j] *= inv;
}

int main() {
    wake_gpu();
    std::vector<int> shifts = {-200, -150, -110, -104, -103, -100, -95, -90, -88, -80, -50, -10, 0, 10, 50, 80, 85, 86, 87, 88, 89, 90, 100, 150, 200};
    int R = shifts.size(); std::vector<float> h(3 * R);
    for (int r = 0; r < R; ++r) for (int j = 0; j < 3; ++j) h[3 * r + j] = (float)(1 + j + shifts[r]);
    float *din, *dres; cudaMalloc(&din, h.size() * 4); cudaMalloc(&dres, 12 * R * 4); cudaMemcpy(din, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    numerics<<<1, 32>>>(dres, din, R); cudaDeviceSynchronize();
    std::vector<float> res(12 * R); cudaMemcpy(res.data(), dres, 12 * R * 4, cudaMemcpyDeviceToHost);
    printf("{\"peak_gbs\":%.1f,\"numerics\":[", peak_gbs());
    auto f = [&](float v) { if (std::isnan(v)) printf("\"nan\""); else if (std::isinf(v)) printf(v > 0 ? "\"inf\"" : "\"-inf\""); else printf("%.9g", v); };
    for (int r = 0; r < R; ++r) {
        printf("%s{\"shift\":%d,\"exp\":[", r ? "," : "", shifts[r]); for (int j = 0; j < 3; ++j) { if (j) printf(","); f(res[12 * r + j]); }
        printf("],\"sum\":"); f(res[12 * r + 3]); printf(",\"plain\":["); for (int j = 0; j < 3; ++j) { if (j) printf(","); f(res[12 * r + 4 + j]); }
        printf("],\"max\":"); f(res[12 * r + 11]); printf(",\"stable\":["); for (int j = 0; j < 3; ++j) { if (j) printf(","); f(res[12 * r + 8 + j]); }
        printf("]}");
    }
    printf("],");
    // timing, 4096 x 4096
    const int N = 4096; auto x = rand_floats((size_t)N * N, -5.f, 5.f, 22);
    float *a, *o, *o2; cudaMalloc(&a, (size_t)N * N * 4); cudaMalloc(&o, (size_t)N * N * 4); cudaMalloc(&o2, (size_t)N * N * 4); cudaMemcpy(a, x.data(), (size_t)N * N * 4, cudaMemcpyHostToDevice);
    auto L = [&](int v, float* dst) { if (v == 0) softmax_naive<<<N, 256>>>(dst, a, N, N); else if (v == 1) softmax_rows<<<N, 256>>>(dst, a, N, N); else if (v == 2) softmax_variant<true, true><<<N, 256>>>(dst, a, N, N); else softmax_variant<false, false><<<N, 256>>>(dst, a, N, N); };
    const char* names[] = {"naive", "reference", "fast_exp", "no_max_pass"};
    printf("\"variants\":[");
    std::vector<float> ref((size_t)N * N), got((size_t)N * N); L(1, o); cudaDeviceSynchronize(); cudaMemcpy(ref.data(), o, (size_t)N * N * 4, cudaMemcpyDeviceToHost);
    for (int v = 0; v < 4; ++v) {
        Timing t = time_it([&] { L(v, o2); }, v == 0 ? 3 : 20, 15);
        L(v, o2); cudaDeviceSynchronize(); cudaMemcpy(got.data(), o2, (size_t)N * N * 4, cudaMemcpyDeviceToHost);
        double maxdiff = 0; for (size_t i = 0; i < got.size(); ++i) maxdiff = std::max(maxdiff, (double)fabs(got[i] - ref[i]));
        printf("%s{\"name\":\"%s\",\"max_diff_vs_reference\":%.4g,", v ? "," : "", names[v], maxdiff); print_t("t", t, true); printf("}");
    }
    printf("]}\n");
    return 0;
}
