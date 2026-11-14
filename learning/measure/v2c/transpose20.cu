// p20: 4096 x 4096 transpose: a plain copy (the speed limit), the puzzle's naive kernel, a tiled kernel without padding, and the reference (tile[32][33]).
// Also: cycles per shared-memory load when 32 lanes read a column of tile[32][32] and of tile[32][33].
#include <cstring>
#define TILE 32
#define BLOCK_ROWS 8
#include "common.h"
#define transpose transpose_naive
#include NAIVE_FILE
#undef transpose
#include SOLUTION_FILE      // transpose: tile[TILE][TILE + 1]

__global__ void copy_kernel(float* out, const float* in, int rows, int cols) {
    int col = blockIdx.x * TILE + threadIdx.x, row0 = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) { int row = row0 + j; if (row < rows && col < cols) out[row * cols + col] = in[row * cols + col]; }
}
__global__ void transpose_unpadded(float* out, const float* in, int rows, int cols) {
    __shared__ float tile[TILE][TILE];
    int col = blockIdx.x * TILE + threadIdx.x, row0 = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) { int row = row0 + j; if (row < rows && col < cols) tile[threadIdx.y + j][threadIdx.x] = in[row * cols + col]; }
    __syncthreads();
    int out_col = blockIdx.y * TILE + threadIdx.x, out_row0 = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) { int out_row = out_row0 + j; if (out_row < cols && out_col < rows) out[out_row * rows + out_col] = tile[threadIdx.x][threadIdx.y + j]; }
}
#define CH 4096
template <int W> __global__ void shared_chain(long long* cyc, int* sink) {
    __shared__ int s[32 * W + 8];
    int t = threadIdx.x;
    for (int i = t; i < 32 * W + 8; i += 32) s[i] = 0;
    __syncwarp();
    int v = t;
    long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < CH; ++i) { v = s[t * W + (v & 1)]; v = s[t * W + (v & 1)]; v = s[t * W + (v & 1)]; v = s[t * W + (v & 1)]; }
    long long t1 = clock64();
    if (t == 0) cyc[0] = t1 - t0;
    sink[t] = v;
}

// throughput: 8 warps (256 threads) issue independent column loads; cycles per warp-wide load = block cycles / (loads per warp * warps)
template <int W> __global__ void shared_tput(long long* cyc, int* sink) {
    __shared__ int s[32 * W + 8];
    int t = threadIdx.x, lane = t & 31;
    for (int i = t; i < 32 * W + 8; i += 256) s[i] = i & 7;
    __syncthreads();
    int acc = 0;
    long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < CH; ++i) { acc += s[lane * W + (i & 3)]; acc += s[lane * W + ((i + 1) & 3)]; acc += s[lane * W + ((i + 2) & 3)]; acc += s[lane * W + ((i + 3) & 3)]; }
    __syncthreads();
    long long t1 = clock64();
    if (t == 0) cyc[0] = t1 - t0;
    sink[t] = acc;
}

int main(int argc, char** argv) {
    const int N = 4096;
    bool ncu = argc > 1 && strcmp(argv[1], "ncu") == 0;
    if (!ncu) wake_gpu();
    std::vector<float> h((size_t)N * N); for (size_t i = 0; i < h.size(); ++i) h[i] = (float)(i % 100003);
    float *in, *out; cudaMalloc(&in, (size_t)N * N * 4); cudaMalloc(&out, (size_t)N * N * 4); cudaMemcpy(in, h.data(), (size_t)N * N * 4, cudaMemcpyHostToDevice);
    dim3 block(TILE, BLOCK_ROWS), grid(N / TILE, N / TILE);
    auto launch = [&](int v) { if (v == 0) copy_kernel<<<grid, block>>>(out, in, N, N); else if (v == 1) transpose_naive<<<grid, block>>>(out, in, N, N); else if (v == 2) transpose_unpadded<<<grid, block>>>(out, in, N, N); else transpose<<<grid, block>>>(out, in, N, N); };
    if (ncu) { for (int v = 0; v < 4; ++v) { launch(v); cudaDeviceSynchronize(); } return 0; }
    const char* names[] = {"copy", "naive", "unpadded", "padded"};
    printf("{\"n\":%d,\"peak_gbs\":%.1f,\"variants\":[", N, peak_gbs());
    std::vector<float> o((size_t)N * N);
    for (int v = 0; v < 4; ++v) {
        Timing t = time_it([&] { launch(v); }, 20, 15);
        launch(v); cudaDeviceSynchronize(); cudaMemcpy(o.data(), out, (size_t)N * N * 4, cudaMemcpyDeviceToHost);
        long wrong = 0;
        for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c) { float want = v == 0 ? h[(size_t)r * N + c] : h[(size_t)c * N + r]; wrong += o[(size_t)r * N + c] != want; }
        printf("%s{\"name\":\"%s\",\"wrong\":%ld,", v ? "," : "", names[v], wrong); print_t("t", t, true); printf("}");
    }
    long long* cy; int* sk; cudaMalloc(&cy, 8); cudaMalloc(&sk, 128);
    std::vector<double> c32, c33; long long c;
    for (int rep = 0; rep < 31; ++rep) {
        shared_chain<32><<<1, 32>>>(cy, sk); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep) c32.push_back((double)c / (CH * 4));
        shared_chain<33><<<1, 32>>>(cy, sk); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep) c33.push_back((double)c / (CH * 4));
    }
    int* sk2; cudaMalloc(&sk2, 1024);
    std::vector<double> p32, p33;
    for (int rep = 0; rep < 31; ++rep) {
        shared_tput<32><<<1, 256>>>(cy, sk2); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep) p32.push_back((double)c / (CH * 4.0 * 8));
        shared_tput<33><<<1, 256>>>(cy, sk2); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep) p33.push_back((double)c / (CH * 4.0 * 8));
    }
    printf("],\"chain32_cycles\":%.2f,\"chain33_cycles\":%.2f,\"tput32_cycles\":%.2f,\"tput33_cycles\":%.2f}\n", median(c32), median(c33), median(p32), median(p33));
    return 0;
}
