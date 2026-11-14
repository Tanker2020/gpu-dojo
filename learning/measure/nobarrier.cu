// Reverses each block's chunk through shared memory with and without __syncthreads(), 50 launches of 4096 blocks each,
// and counts output values that differ from the right answer. Output: JSON on stdout.
#include <cstdio>
#include <vector>
template<int TPB, bool BAR> __global__ void rev(float* out, const float* a) {
    __shared__ float tile[TPB];
    int t = threadIdx.x, i = blockIdx.x * TPB + t;
    tile[t] = a[i];
    if (BAR) __syncthreads();
    out[i] = tile[TPB - 1 - t];
}
static bool first = true;
template<int TPB, bool BAR> int run() {
    int n = TPB * 4096; std::vector<float> h(n), o(n);
    for (int i = 0; i < n; ++i) h[i] = i + 1;
    float *a, *b; cudaMalloc(&a, n*4); cudaMalloc(&b, n*4); cudaMemcpy(a, h.data(), n*4, cudaMemcpyHostToDevice);
    int bad = 0;
    for (int rep = 0; rep < 50; ++rep) {
        cudaMemset(b, 0, n*4);
        rev<TPB, BAR><<<4096, TPB>>>(b, a); cudaDeviceSynchronize();
        cudaMemcpy(o.data(), b, n*4, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) { int blk = i / TPB, t = i % TPB; if (o[i] != h[blk*TPB + TPB-1-t]) ++bad; }
    }
    printf("%s{\"threads_per_block\":%d,\"barrier\":%s,\"values_checked\":%lld,\"wrong\":%d}", first ? "" : ",", TPB, BAR ? "true" : "false", 50LL * n, bad); first = false; return bad;
}
int main() { printf("{\"runs\":["); run<8,false>(); run<8,true>(); run<256,false>(); run<256,true>(); run<1024,false>(); printf("]}\n"); }
