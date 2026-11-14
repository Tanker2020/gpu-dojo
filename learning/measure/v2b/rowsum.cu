// p14: the puzzle's row_sum (reference solution, TPB = 256, one block per row) on three shapes, and against a version in which each thread
// sums one contiguous piece of the row (so neighbouring threads read addresses far apart).
#include "bench.h"
#define TPB 256
#include SOLUTION_FILE

__global__ void row_sum_chunks(float* out, const float* a, int rows, int cols) {
    __shared__ float partial[TPB];
    int t = threadIdx.x, row = blockIdx.x;
    int per = cols / TPB;                       // cols is a multiple of 256 here
    const float* r = a + (size_t)row * cols + (size_t)t * per;
    float sum = 0.f;
    for (int c = 0; c < per; ++c) sum += r[c];
    partial[t] = sum;
    __syncthreads();
    for (int stride = TPB / 2; stride > 0; stride /= 2) { if (t < stride) partial[t] += partial[t + stride]; __syncthreads(); }
    if (t == 0) out[row] = partial[0];
}
struct Shape { const char* key; int rows, cols; };
int main() {
    wake_gpu();
    int bus, memclk; cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0); cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    double peak = 2.0 * memclk * 1e3 * (bus / 8.0) / 1e9;
    Shape shapes[] = {{"s512x4096", 512, 4096}, {"s4096x4096", 4096, 4096}, {"s4x16M", 4, 1 << 24}};
    printf("{\"sms\":%d,\"peak_gbs\":%.1f,\"items\":[", sms, peak);
    for (int k = 0; k < 3; ++k) {
        Shape s = shapes[k]; size_t n = (size_t)s.rows * s.cols;
        std::vector<float> h(n); for (size_t i = 0; i < n; ++i) h[i] = (float)((i * 7) % 10);
        float *a, *o1, *o2; cudaMalloc(&a, n * 4); cudaMalloc(&o1, s.rows * 4); cudaMalloc(&o2, s.rows * 4); cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice);
        int reps = n * 4 <= (16u << 20) ? 100 : 10;
        Timing t1 = time_it([&] { row_sum<<<s.rows, TPB>>>(o1, a, s.rows, s.cols); }, reps, 15);
        Timing t2 = time_it([&] { row_sum_chunks<<<s.rows, TPB>>>(o2, a, s.rows, s.cols); }, reps, 15);
        std::vector<float> r1(s.rows), r2(s.rows); cudaMemcpy(r1.data(), o1, s.rows * 4, cudaMemcpyDeviceToHost); cudaMemcpy(r2.data(), o2, s.rows * 4, cudaMemcpyDeviceToHost);
        long bad = 0; for (int r = 0; r < s.rows; ++r) { double ex = 0; for (int c = 0; c < s.cols; ++c) ex += h[(size_t)r * s.cols + c]; bad += (r1[r] != (float)ex) + (r2[r] != (float)ex); }
        printf("%s{\"shape\":\"%s\",\"rows\":%d,\"cols\":%d,\"bytes\":%zu,\"wrong\":%ld,", k ? "," : "", s.key, s.rows, s.cols, n * 4, bad);
        print_t("block_stride", t1); print_t("chunks", t2, true); printf("}");
        cudaFree(a); cudaFree(o1); cudaFree(o2);
    }
    printf("]}\n");
    return 0;
}
