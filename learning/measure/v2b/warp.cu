// p17: (1) the values of the 32 lanes after each shuffle on the real GPU; (2) cycles per dependent shuffle, add and shared-memory load;
// (3) the puzzle's warp_sum (reference solution) against a per-warp sum in shared memory with barriers, on 2^20 and 2^26 floats.
#include <cstring>
#include "bench.h"
#include SOLUTION_FILE

// one warp, values in, the 32 values after every shuffle out. mode 0: shfl_down 16..1, 1: shfl_down 1..16, 2: shfl_xor 16..1
__global__ void dump(int* out, const int* in, int mode) {
    int L = threadIdx.x, v = in[L];
    int offs[5] = {16, 8, 4, 2, 1};
    for (int s = 0; s < 5; ++s) {
        int off = mode == 1 ? offs[4 - s] : offs[s];
        v += mode == 2 ? __shfl_xor_sync(0xffffffff, v, off) : __shfl_down_sync(0xffffffff, v, off);
        out[s * 32 + L] = v;
    }
}
// dependent chains, one warp, N rounds each
#define CH 4096
__global__ void chain_shfl(long long* cyc, float* sink, float x) { float v = x + threadIdx.x; long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < CH; ++i) { v = __shfl_xor_sync(0xffffffff, v, 1); v = __shfl_xor_sync(0xffffffff, v, 2); v = __shfl_xor_sync(0xffffffff, v, 4); v = __shfl_xor_sync(0xffffffff, v, 8); }
    long long t1 = clock64(); if (threadIdx.x == 0) cyc[0] = t1 - t0; sink[threadIdx.x] = v; }
__global__ void chain_add(long long* cyc, float* sink, float x) { float v = x + threadIdx.x; float k = x * 0.5f; long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < CH; ++i) { v = __fadd_rn(v, k); v = __fadd_rn(v, k); v = __fadd_rn(v, k); v = __fadd_rn(v, k); }
    long long t1 = clock64(); if (threadIdx.x == 0) cyc[0] = t1 - t0; sink[threadIdx.x] = v; }
__global__ void chain_shared(long long* cyc, int* sink, int start) { __shared__ int s[64]; int t = threadIdx.x; s[t] = (t + 5) % 32; s[t + 32] = (t + 5) % 32; __syncwarp(); int idx = (t + start) % 32; long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < CH; ++i) { idx = s[idx]; idx = s[idx]; idx = s[idx]; idx = s[idx]; }
    long long t1 = clock64(); if (t == 0) cyc[0] = t1 - t0; sink[t] = idx; }

// per-warp sums in shared memory: the 256 threads of a block are 8 warps; each warp's 32 values are reduced with a tree and barriers
__global__ void warp_sum_shared(float* out, const float* a, int size) {
    __shared__ float x[256];
    int t = threadIdx.x, i = blockIdx.x * blockDim.x + t, lane = t & 31, w = t >> 5;
    x[t] = (i < size) ? a[i] : 0.0f;
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) { if (lane < s) x[t] += x[t + s]; __syncthreads(); }
    if (lane == 0 && (i - lane) < size) out[i / 32] = x[t];
}
__global__ void warp_sum_early(float* out, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    if (i >= size) return;
    float v = a[i];
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    if (lane == 0) out[i / 32] = v;
}

int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "early") == 0) {      // correctness of the early-return version, small program for compute-sanitizer
        long bad_total = 0;
        for (int size : {32, 100, 1000, 1 << 20}) {
            std::vector<float> h(size); for (int i = 0; i < size; ++i) h[i] = (float)(i % 10);
            int nw = (size + 31) / 32, blocks = (size + 255) / 256;
            float *a, *o; cudaMalloc(&a, size * 4); cudaMalloc(&o, nw * 4); cudaMemset(o, 0, nw * 4); cudaMemcpy(a, h.data(), size * 4, cudaMemcpyHostToDevice);
            warp_sum_early<<<blocks, 256>>>(o, a, size); cudaDeviceSynchronize();
            std::vector<float> r(nw); cudaMemcpy(r.data(), o, nw * 4, cudaMemcpyDeviceToHost);
            long bad = 0; for (int w = 0; w < nw; ++w) { double s = 0; for (int j = w * 32; j < std::min(size, w * 32 + 32); ++j) s += h[j]; bad += r[w] != (float)s; }
            printf("size %d: %ld wrong of %d\n", size, bad, nw); bad_total += bad;
            cudaFree(a); cudaFree(o);
        }
        return bad_total != 0;
    }
    wake_gpu();
    std::vector<int> in = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3, 2, 7, 9, 5};
    int *din, *dout; cudaMalloc(&din, 128); cudaMalloc(&dout, 5 * 128); cudaMemcpy(din, in.data(), 128, cudaMemcpyHostToDevice);
    printf("{\"lane_dump\":{\"input\":[");
    for (int i = 0; i < 32; ++i) printf("%s%d", i ? "," : "", in[i]);
    printf("]");
    const char* names[] = {"down_16_to_1", "down_1_to_16", "xor_16_to_1"};
    for (int m = 0; m < 3; ++m) {
        dump<<<1, 32>>>(dout, din, m); cudaDeviceSynchronize();
        std::vector<int> r(160); cudaMemcpy(r.data(), dout, 5 * 128, cudaMemcpyDeviceToHost);
        printf(",\"%s\":[", names[m]);
        for (int s = 0; s < 5; ++s) { printf("%s[", s ? "," : ""); for (int L = 0; L < 32; ++L) printf("%s%d", L ? "," : "", r[s * 32 + L]); printf("]"); }
        printf("]");
    }
    printf("},");
    long long* cy; float* sinkf; int* sinki; cudaMalloc(&cy, 8); cudaMalloc(&sinkf, 128); cudaMalloc(&sinki, 128);
    std::vector<double> cs, ca, cm; long long c;
    for (int rep = 0; rep < 31; ++rep) {
        chain_shfl<<<1, 32>>>(cy, sinkf, 1.f + rep); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep) cs.push_back((double)c / (CH * 4));
        chain_add<<<1, 32>>>(cy, sinkf, 1.f + rep); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep) ca.push_back((double)c / (CH * 4));
        chain_shared<<<1, 32>>>(cy, sinki, rep); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep) cm.push_back((double)c / (CH * 4));
    }
    printf("\"shfl_cycles\":%.2f,\"add_cycles\":%.2f,\"shared_load_cycles\":%.2f,\"items\":[", median(cs), median(ca), median(cm));
    for (int lg : {20, 26}) {
        size_t n = (size_t)1 << lg; std::vector<float> h(n); for (size_t i = 0; i < n; ++i) h[i] = (float)(i % 10);
        int nw = n / 32, blocks = n / 256;
        float *a, *o1, *o2; cudaMalloc(&a, n * 4); cudaMalloc(&o1, nw * 4); cudaMalloc(&o2, nw * 4); cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice);
        int reps = lg == 20 ? 200 : 10;
        Timing t1 = time_it([&] { warp_sum<<<blocks, 256>>>(o1, a, (int)n); }, reps, 15);
        Timing t2 = time_it([&] { warp_sum_shared<<<blocks, 256>>>(o2, a, (int)n); }, reps, 15);
        std::vector<float> r1(nw), r2(nw); cudaMemcpy(r1.data(), o1, nw * 4, cudaMemcpyDeviceToHost); cudaMemcpy(r2.data(), o2, nw * 4, cudaMemcpyDeviceToHost);
        long bad = 0; for (int w = 0; w < nw; ++w) bad += r1[w] != r2[w];
        printf("%s{\"lg\":%d,\"n\":%zu,\"mismatches\":%ld,", lg == 20 ? "" : ",", lg, n, bad);
        print_t("shuffle", t1); print_t("shared", t2, true); printf("}");
        cudaFree(a); cudaFree(o1); cudaFree(o2);
    }
    printf("]}\n");
    return 0;
}
