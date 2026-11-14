// p13: time of each of the three launches of the two-level scan (the puzzle's reference kernels, TPB = 256) at 65536 numbers, and of the three launches together.
#include "bench.h"
#define TPB 256
#include SOLUTION_FILE
int main() {
    wake_gpu();
    int n = 65536, nb = n / TPB;
    std::vector<float> h(n); for (int i = 0; i < n; ++i) h[i] = (float)(i % 10);
    float *a, *o, *s, *ss; cudaMalloc(&a, n * 4); cudaMalloc(&o, n * 4); cudaMalloc(&s, nb * 4); cudaMalloc(&ss, nb * 4);
    cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice);
    auto k1 = [&] { scan_blocks<<<nb, TPB>>>(o, a, s, n); };
    auto k2 = [&] { scan_blocks<<<1, TPB>>>(ss, s, nullptr, nb); };
    auto k3 = [&] { add_offsets<<<nb, TPB>>>(o, ss, n); };
    k1(); k2(); k3(); cudaDeviceSynchronize();
    std::vector<float> r(n); cudaMemcpy(r.data(), o, n * 4, cudaMemcpyDeviceToHost);
    double acc = 0; long bad = 0; for (int i = 0; i < n; ++i) { acc += h[i]; bad += r[i] != (float)acc; }
    Timing t1 = time_it(k1, 200, 15), t2 = time_it(k2, 200, 15), t3 = time_it(k3, 200, 15);
    Timing tall = time_it([&] { k1(); k2(); k3(); }, 100, 15);
    printf("{\"n\":%d,\"blocks\":%d,\"wrong\":%ld,", n, nb, bad);
    print_t("k1", t1); print_t("k2", t2); print_t("k3", t3); print_t("all", tall, true);
    printf("}\n");
    return 0;
}
