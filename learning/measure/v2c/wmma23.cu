// p23: (1) which element of the 16 x 16 tile each lane holds in a wmma fragment (read back from the GPU);
//      (2) error of the tensor-core result against a double-precision result, for float and half accumulation, and against the scalar float kernel;
//      (3) time of the puzzle's wmma_gemm, its naive kernel and cublasGemmEx at 2048^3.
#include <cstring>
#include <mma.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "common.h"
#define wmma_gemm wmma_gemm_naive
#include NAIVE_FILE
#undef wmma_gemm
#include SOLUTION_FILE
using namespace nvcuda;

__global__ void layout_kernel(const __half* in, const float* fin, float* oa, float* ob, float* oc) {
    int lane = threadIdx.x;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::load_matrix_sync(a, in, 16); wmma::load_matrix_sync(b, in, 16); wmma::load_matrix_sync(c, fin, 16, wmma::mem_row_major);
    for (int i = 0; i < a.num_elements; ++i) oa[lane * 16 + i] = __half2float(a.x[i]);
    for (int i = 0; i < b.num_elements; ++i) ob[lane * 16 + i] = __half2float(b.x[i]);
    for (int i = 0; i < c.num_elements; ++i) oc[lane * 8 + i] = c.x[i];
}
// the puzzle's kernel, with a half accumulator
__global__ void wmma_half_acc(const __half* A, const __half* B, __half* C, int M, int N, int K) {
    int warp = threadIdx.x / 32, row0 = (blockIdx.y * 2 + warp / 2) * 16, col0 = (blockIdx.x * 2 + warp % 2) * 16;
    if (row0 >= M || col0 >= N) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc;
    wmma::fill_fragment(acc, __float2half(0.0f));
    for (int k0 = 0; k0 < K; k0 += 16) { wmma::load_matrix_sync(a, A + (size_t)row0 * K + k0, K); wmma::load_matrix_sync(b, B + (size_t)k0 * N + col0, N); wmma::mma_sync(acc, a, b, acc); }
    wmma::store_matrix_sync(C + (size_t)row0 * N + col0, acc, N, wmma::mem_row_major);
}
// scalar float kernel on unrounded float inputs
__global__ void fp32_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * 16 + threadIdx.y, col = blockIdx.x * 16 + threadIdx.x; if (row >= M || col >= N) return;
    float acc = 0.f; for (int k = 0; k < K; ++k) acc += A[(size_t)row * K + k] * B[(size_t)k * N + col]; C[(size_t)row * N + col] = acc;
}

int main() {
    wake_gpu();
    int sms; double peak = peak_gbs(&sms);
    // ---- (1) layout
    std::vector<__half> hin(256); std::vector<float> fin(256);
    for (int i = 0; i < 256; ++i) { hin[i] = __float2half((float)i); fin[i] = (float)i; }
    __half* din; float *dfin, *oa, *ob, *oc; cudaMalloc(&din, 512); cudaMalloc(&dfin, 1024); cudaMalloc(&oa, 32 * 16 * 4); cudaMalloc(&ob, 32 * 16 * 4); cudaMalloc(&oc, 32 * 8 * 4);
    cudaMemcpy(din, hin.data(), 512, cudaMemcpyHostToDevice); cudaMemcpy(dfin, fin.data(), 1024, cudaMemcpyHostToDevice);
    layout_kernel<<<1, 32>>>(din, dfin, oa, ob, oc); cudaDeviceSynchronize();
    std::vector<float> ra(512), rb(512), rc(256); cudaMemcpy(ra.data(), oa, 2048, cudaMemcpyDeviceToHost); cudaMemcpy(rb.data(), ob, 2048, cudaMemcpyDeviceToHost); cudaMemcpy(rc.data(), oc, 1024, cudaMemcpyDeviceToHost);
    auto dump = [&](const char* name, std::vector<float>& r, int per) { printf("\"%s\":[", name); for (int l = 0; l < 32; ++l) { printf("%s[", l ? "," : ""); for (int i = 0; i < per; ++i) printf("%s%d", i ? "," : "", (int)r[l * per + i]); printf("]"); } printf("]"); };
    printf("{\"peak_gbs\":%.1f,\"layout\":{", peak); dump("a", ra, 16); printf(","); dump("b", rb, 16); printf(","); dump("acc", rc, 8); printf("},");
    // ---- (2) precision at 2048^3
    const int N = 2048, ROWS = 64;
    auto Af = rand_floats((size_t)N * N, -1.f, 1.f, 2300 + N * 3 + N), Bf = rand_floats((size_t)N * N, -1.f, 1.f, 2400 + N * 5 + N);
    std::vector<__half> A(Af.size()), B(Bf.size()); std::vector<float> Ar(Af.size()), Br(Bf.size());
    for (size_t i = 0; i < Af.size(); ++i) { A[i] = __float2half(Af[i]); Ar[i] = __half2float(A[i]); }
    for (size_t i = 0; i < Bf.size(); ++i) { B[i] = __float2half(Bf[i]); Br[i] = __half2float(B[i]); }
    std::vector<double> ref_r((size_t)ROWS * N), ref_u((size_t)ROWS * N);   // double results of the first ROWS rows: from rounded inputs, from unrounded inputs
    for (int i = 0; i < ROWS; ++i) for (int k = 0; k < N; ++k) { double a1 = Ar[(size_t)i * N + k], a2 = Af[(size_t)i * N + k]; for (int j = 0; j < N; ++j) { ref_r[(size_t)i * N + j] += a1 * (double)Br[(size_t)k * N + j]; ref_u[(size_t)i * N + j] += a2 * (double)Bf[(size_t)k * N + j]; } }
    __half *dA, *dB, *dCh; float *dC, *dAf, *dBf, *dCf; size_t nn = (size_t)N * N;
    cudaMalloc(&dA, nn * 2); cudaMalloc(&dB, nn * 2); cudaMalloc(&dC, nn * 4); cudaMalloc(&dCh, nn * 2); cudaMalloc(&dAf, nn * 4); cudaMalloc(&dBf, nn * 4); cudaMalloc(&dCf, nn * 4);
    cudaMemcpy(dA, A.data(), nn * 2, cudaMemcpyHostToDevice); cudaMemcpy(dB, B.data(), nn * 2, cudaMemcpyHostToDevice); cudaMemcpy(dAf, Af.data(), nn * 4, cudaMemcpyHostToDevice); cudaMemcpy(dBf, Bf.data(), nn * 4, cudaMemcpyHostToDevice);
    dim3 grid(N / 32, N / 32), blk(128);
    wmma_gemm<<<grid, blk>>>(dA, dB, dC, N, N, N); wmma_half_acc<<<grid, blk>>>(dA, dB, dCh, N, N, N); wmma_gemm_naive<<<grid, blk>>>(dA, dB, dCf, N, N, N); cudaDeviceSynchronize();
    std::vector<float> C(nn), Cf(nn); std::vector<__half> Ch(nn);
    cudaMemcpy(C.data(), dC, nn * 4, cudaMemcpyDeviceToHost); cudaMemcpy(Ch.data(), dCh, nn * 2, cudaMemcpyDeviceToHost); cudaMemcpy(Cf.data(), dCf, nn * 4, cudaMemcpyDeviceToHost);
    struct Err { double max = 0, mean = 0; };
    auto err = [&](auto get, const std::vector<double>& ref) { Err e; for (size_t i = 0; i < (size_t)ROWS * N; ++i) { double d = fabs(get(i) - ref[i]); e.max = std::max(e.max, d); e.mean += d; } e.mean /= (double)ROWS * N; return e; };
    Err e_wmma = err([&](size_t i) { return (double)C[i]; }, ref_r), e_half = err([&](size_t i) { return (double)__half2float(Ch[i]); }, ref_r), e_fp32 = err([&](size_t i) { return (double)Cf[i]; }, ref_r);
    Err e_wmma_u = err([&](size_t i) { return (double)C[i]; }, ref_u);
    double rms = 0, mx = 0; for (size_t i = 0; i < (size_t)ROWS * N; ++i) { rms += ref_r[i] * ref_r[i]; mx = std::max(mx, fabs(ref_r[i])); } rms = sqrt(rms / ((double)ROWS * N));
    printf("\"precision\":{\"n\":%d,\"rows_checked\":%d,\"result_rms\":%.4f,\"result_max_abs\":%.4f,", N, ROWS, rms, mx);
    printf("\"wmma_float_acc\":{\"max\":%.4g,\"mean\":%.4g},\"wmma_half_acc\":{\"max\":%.4g,\"mean\":%.4g},\"scalar_float\":{\"max\":%.4g,\"mean\":%.4g},\"wmma_vs_unrounded_inputs\":{\"max\":%.4g,\"mean\":%.4g}},",
           e_wmma.max, e_wmma.mean, e_half.max, e_half.mean, e_fp32.max, e_fp32.mean, e_wmma_u.max, e_wmma_u.mean);
    // ---- (3) time
    cublasHandle_t hd; cublasCreate(&hd); float one = 1.f, zero = 0.f;
    auto cub = [&] { cublasGemmEx(hd, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dB, CUDA_R_16F, N, dA, CUDA_R_16F, N, &zero, dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); };
    Timing tw = time_it([&] { wmma_gemm<<<grid, blk>>>(dA, dB, dC, N, N, N); }, 10, 15);
    Timing tn = time_it([&] { wmma_gemm_naive<<<grid, blk>>>(dA, dB, dCf, N, N, N); }, 3, 15);
    Timing tc = time_it(cub, 10, 15);
    cudaMemcpy(Cf.data(), dC, nn * 4, cudaMemcpyDeviceToHost);   // cublas result (row-major C = A*B via swapped operands)
    std::vector<float> Cw(nn); wmma_gemm<<<grid, blk>>>(dA, dB, dC, N, N, N); cudaDeviceSynchronize(); cudaMemcpy(Cw.data(), dC, nn * 4, cudaMemcpyDeviceToHost);
    double cdiff = 0; for (size_t i = 0; i < nn; ++i) cdiff = std::max(cdiff, (double)fabs(Cw[i] - Cf[i]));
    printf("\"times\":{\"cublas_vs_wmma_max_diff\":%.4g,", cdiff); print_t("wmma", tw); print_t("naive", tn); print_t("cublas", tc, true); printf("}}\n");
    return 0;
}
