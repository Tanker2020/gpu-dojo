// p10: the puzzle's tree reduction (reference solution, TPB = 256) against one thread adding 256 products one after the other.
// The cycle counts come from clock64() read by thread 0 at the start and the end of the kernel body (the whole body: loads, products, reduction).
#include "bench.h"
#define TPB 256
#include SOLUTION_FILE

// The same body as the reference solution, with clock64() around it (the solution itself cannot be edited).
__global__ void dot_timed(float* out, long long* cyc, const float* a, const float* b, int size) {
    __shared__ float partial[TPB];
    int t = threadIdx.x;
    long long t0 = clock64();
    partial[t] = (t < size) ? a[t] * b[t] : 0.0f;
    __syncthreads();
    for (int stride = TPB / 2; stride > 0; stride /= 2) {
        if (t < stride) partial[t] += partial[t + stride];
        __syncthreads();
    }
    if (t == 0) { out[0] = partial[0]; cyc[0] = clock64() - t0; }
}
__global__ void dot_serial_timed(float* out, long long* cyc, const float* a, const float* b, int size) {
    long long t0 = clock64();
    float s = 0.f;
    for (int i = 0; i < size; ++i) s += a[i] * b[i];
    out[0] = s; cyc[0] = clock64() - t0;
}
__global__ void dot_serial(float* out, const float* a, const float* b, int size) { float s = 0.f; for (int i = 0; i < size; ++i) s += a[i] * b[i]; out[0] = s; }

int main() {
    wake_gpu();
    int n = 256;
    std::vector<float> ha(n), hb(n); double ref = 0;
    for (int i = 0; i < n; ++i) { ha[i] = (float)((i * 7) % 19 - 9); hb[i] = (float)((i * 5) % 19 - 9); ref += (double)ha[i] * hb[i]; }
    float *a, *b, *o; long long* cy;
    cudaMalloc(&a, n * 4); cudaMalloc(&b, n * 4); cudaMalloc(&o, 4); cudaMalloc(&cy, 8);
    cudaMemcpy(a, ha.data(), n * 4, cudaMemcpyHostToDevice); cudaMemcpy(b, hb.data(), n * 4, cudaMemcpyHostToDevice);
    std::vector<double> ct, cs;
    float r1 = 0, r2 = 0, r3 = 0;
    for (int rep = 0; rep < 201; ++rep) {
        long long c; 
        dot_timed<<<1, TPB>>>(o, cy, a, b, n); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep >= 1) ct.push_back((double)c); cudaMemcpy(&r1, o, 4, cudaMemcpyDeviceToHost);
        dot_serial_timed<<<1, 1>>>(o, cy, a, b, n); cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost); if (rep >= 1) cs.push_back((double)c); cudaMemcpy(&r2, o, 4, cudaMemcpyDeviceToHost);
    }
    dot<<<1, TPB>>>(o, a, b, n); cudaMemcpy(&r3, o, 4, cudaMemcpyDeviceToHost);
    Timing te = time_it([&] { dot<<<1, TPB>>>(o, a, b, n); }, 1000, 15);
    Timing ts = time_it([&] { dot_serial<<<1, 1>>>(o, a, b, n); }, 1000, 15);
    printf("{\"size\":%d,\"expected\":%.1f,\"tree_result\":%.1f,\"serial_result\":%.1f,\"solution_result\":%.1f,\"tree_cycles\":%.0f,\"serial_cycles\":%.0f,", n, ref, r1, r2, r3, median(ct), median(cs));
    print_t("tree_launch", te); print_t("serial_launch", ts, true);
    printf("}\n");
    return 0;
}
