// Times the kernels of puzzles 2 to 7 at sizes the tests do not use, so that claims in the lessons rest on a measurement.
// Output: one JSON object on stdout. Built by learning/measure/measure_v2a.py, which runs it several times.
// Kernels from the puzzles are used unmodified where they can be launched at this size (p06 add_ten_blocks, p07 add_ten_2d_blocks);
// p02, p03, p04 and p05 solutions run in one block, so their bodies are repeated here with the global index from puzzles 6 and 7.
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include P06_FILE
#include P07_FILE

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

template <class F> static void time_it(F f, int reps, int samples, double* med, double* mn, double* mx) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) f();
    cudaDeviceSynchronize();
    std::vector<double> t;
    for (int s = 0; s < samples; ++s) {
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i) f();
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms / reps);
    }
    *med = median(t); *mn = *std::min_element(t.begin(), t.end()); *mx = *std::max_element(t.begin(), t.end());
    cudaGetLastError();
}

__global__ void burn(float* x, int n) { float v = threadIdx.x; for (int i = 0; i < n; ++i) v = v * 1.0001f + 0.5f; x[blockIdx.x * blockDim.x + threadIdx.x] = v; }

// p02: out[i] = a[i] + b[i], plus K dependent multiply-adds on the sum
template <int K> __global__ void zip_k(float* out, const float* a, const float* b, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float v = a[i] + b[i];
        #pragma unroll
        for (int k = 0; k < K; ++k) v = v * 1.0001f + 0.5f;
        out[i] = v;
    }
}
// p03: the same add_ten with and without the guard
__global__ void ten_guard(float* out, const float* a, int size) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < size) out[i] = a[i] + 10.0f; }
__global__ void ten_noguard(float* out, const float* a, int size) { int i = blockIdx.x * blockDim.x + threadIdx.x; out[i] = a[i] + 10.0f; }
// p04: x is the column (as the puzzle says) against x is the row
__global__ void ten_xrow(float* out, const float* a, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) { int idx = row * cols + col; out[idx] = a[idx] + 10.0f; }
}
// p05: broadcast_add with the global index, and a kernel that writes the same output without reading anything
__global__ void bcast(float* out, const float* a, const float* b, int size) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < size && col < size) out[row * size + col] = a[col] + b[row];
}
__global__ void bcast_fill(float* out, int size) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < size && col < size) out[row * size + col] = (float)(col + row);
}

static bool first_item = true;
static void item(const char* group, const char* key, double med, double mn, double mx, const char* extra = "") {
    printf("%s{\"group\":\"%s\",\"key\":\"%s\",\"ms\":%.5f,\"ms_min\":%.5f,\"ms_max\":%.5f%s}", first_item ? "" : ",", group, key, med, mn, mx, extra);
    first_item = false;
}

int main() {
    // wake the GPU: a busy kernel of about one second, so that clocks are at working level
    { float* x; cudaMalloc(&x, 1 << 20); for (int k = 0; k < 6; ++k) burn<<<256, 256>>>(x, 400000); cudaDeviceSynchronize(); cudaFree(x); }
    int dev = 0, memclk = 0, bus = 0, sms = 0, maxtpb = 0, l2 = 0;
    cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&maxtpb, cudaDevAttrMaxThreadsPerBlock, dev);
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    double peak_gbs = 2.0 * memclk * 1e3 * (bus / 8.0) / 1e9;
    printf("{\"peak_gbs\":%.1f,\"mem_clock_khz\":%d,\"bus_bits\":%d,\"sms\":%d,\"max_threads_per_block\":%d,\"l2_bytes\":%d,\"items\":[", peak_gbs, memclk, bus, sms, maxtpb, l2);
    double m, lo, hi;

    // ---- p02 and p03: 2^26 floats
    {
        int n = 1 << 26; size_t B = (size_t)n * 4;
        float *a, *b, *o; cudaMalloc(&a, B); cudaMalloc(&b, B); cudaMalloc(&o, B);
        cudaMemset(a, 0, B); cudaMemset(b, 0, B);
        int g = n / 256;
        char ex[200];
        auto rec = [&](const char* key, double bytes_per_elem) {
            snprintf(ex, sizeof ex, ",\"gbs\":%.1f,\"n\":%d", bytes_per_elem * n / (m * 1e-3) / 1e9, n); item("zip", key, m, lo, hi, ex);
        };
        time_it([&] { zip_k<0><<<g, 256>>>(o, a, b, n); }, 5, 15, &m, &lo, &hi); rec("add", 12);
        time_it([&] { zip_k<16><<<g, 256>>>(o, a, b, n); }, 5, 15, &m, &lo, &hi); rec("add_16", 12);
        time_it([&] { zip_k<64><<<g, 256>>>(o, a, b, n); }, 5, 15, &m, &lo, &hi); rec("add_64", 12);
        time_it([&] { zip_k<256><<<g, 256>>>(o, a, b, n); }, 5, 15, &m, &lo, &hi); rec("add_256", 12);
        time_it([&] { zip_k<1024><<<g, 256>>>(o, a, b, n); }, 5, 15, &m, &lo, &hi); rec("add_1024", 12);
        time_it([&] { ten_guard<<<g, 256>>>(o, a, n); }, 5, 15, &m, &lo, &hi); rec("ten_guard", 8);
        time_it([&] { ten_noguard<<<g, 256>>>(o, a, n); }, 5, 15, &m, &lo, &hi); rec("ten_noguard", 8);
        cudaFree(a); cudaFree(b); cudaFree(o);
    }
    // ---- p06: block size, the puzzle's own kernel
    for (int lg : {20, 24}) {
        int n = 1 << lg; size_t B = (size_t)n * 4;
        float *a, *o; cudaMalloc(&a, B); cudaMalloc(&o, B); cudaMemset(a, 0, B);
        for (int tpb : {32, 64, 128, 256, 512, 1024}) {
            char key[32], ex[256]; snprintf(key, sizeof key, "n%d_t%d", lg, tpb);
            int g = (n + tpb - 1) / tpb;
            time_it([&] { add_ten_blocks<<<g, tpb>>>(o, a, n); }, lg == 20 ? 200 : 10, 15, &m, &lo, &hi);
            int occ = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, add_ten_blocks, tpb, 0);
            snprintf(ex, sizeof ex, ",\"threads_per_block\":%d,\"blocks\":%d,\"n\":%d,\"gbs\":%.1f,\"resident_blocks_per_sm\":%d,\"resident_threads_per_sm\":%d", tpb, g, n, 8.0 * n / (m * 1e-3) / 1e9, occ, occ * tpb);
            item("blocksize", key, m, lo, hi, ex);
        }
        cudaFree(a); cudaFree(o);
    }
    // ---- p04 and p07: 8192 x 8192
    {
        int R = 8192, C = 8192; size_t B = (size_t)R * C * 4;
        float *a, *o; cudaMalloc(&a, B); cudaMalloc(&o, B); cudaMemset(a, 0, B);
        char ex[160];
        { dim3 bl(16, 16), gr(C / 16, R / 16); time_it([&] { add_ten_2d_blocks<<<gr, bl>>>(o, a, R, C); }, 5, 15, &m, &lo, &hi);
          snprintf(ex, sizeof ex, ",\"gbs\":%.1f", 8.0 * R * C / (m * 1e-3) / 1e9); item("xy", "x_col", m, lo, hi, ex); }
        { dim3 bl(16, 16), gr(R / 16, C / 16); time_it([&] { ten_xrow<<<gr, bl>>>(o, a, R, C); }, 5, 15, &m, &lo, &hi);
          snprintf(ex, sizeof ex, ",\"gbs\":%.1f", 8.0 * R * C / (m * 1e-3) / 1e9); item("xy", "x_row", m, lo, hi, ex); }
        int shapes[][2] = {{32, 8}, {16, 16}, {8, 32}, {4, 64}, {2, 128}, {1, 256}};
        for (auto& s : shapes) {
            dim3 bl(s[0], s[1]), gr((C + s[0] - 1) / s[0], (R + s[1] - 1) / s[1]);
            char key[32]; snprintf(key, sizeof key, "shape_%dx%d", s[0], s[1]);
            time_it([&] { add_ten_2d_blocks<<<gr, bl>>>(o, a, R, C); }, 5, 15, &m, &lo, &hi);
            snprintf(ex, sizeof ex, ",\"bx\":%d,\"by\":%d,\"gbs\":%.1f", s[0], s[1], 8.0 * R * C / (m * 1e-3) / 1e9); item("shape", key, m, lo, hi, ex);
        }
        cudaFree(a); cudaFree(o);
    }
    // ---- p05: 8192 x 8192 output
    {
        int n = 8192; size_t B = (size_t)n * n * 4;
        float *a, *b, *o; cudaMalloc(&a, n * 4); cudaMalloc(&b, n * 4); cudaMalloc(&o, B); cudaMemset(a, 0, n * 4); cudaMemset(b, 0, n * 4);
        dim3 bl(16, 16), gr(n / 16, n / 16);
        time_it([&] { bcast<<<gr, bl>>>(o, a, b, n); }, 5, 15, &m, &lo, &hi); item("bcast", "broadcast_add", m, lo, hi);
        time_it([&] { bcast_fill<<<gr, bl>>>(o, n); }, 5, 15, &m, &lo, &hi); item("bcast", "write_only", m, lo, hi);
        cudaFree(a); cudaFree(b); cudaFree(o);
    }
    printf("]}\n");
    return 0;
}
