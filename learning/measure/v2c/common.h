// Helpers shared by the V2 batch 3 measurement programs (on top of ../v2b/bench.h).
#pragma once
#include "../v2b/bench.h"
#include <cmath>
static double peak_gbs(int* sms = nullptr) {
    int bus, memclk, n; cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0); cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0); if (sms) *sms = n;
    return 2.0 * memclk * 1e3 * (bus / 8.0) / 1e9;
}
static std::vector<float> rand_floats(size_t n, float lo, float hi, unsigned seed) {
    std::vector<float> h(n); unsigned s = seed;
    for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; h[i] = lo + (hi - lo) * (((s >> 8) & 0xffff) / 65535.0f); }
    return h;
}
