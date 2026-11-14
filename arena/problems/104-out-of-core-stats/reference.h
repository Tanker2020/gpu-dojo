// CPU reference for 104: sum (double), min, max and a 256-bin histogram of floats in [0, 1].
// bin(x) = min(255, (int)(x * 256))   (x * 256 is exact in float, so GPU and CPU agree bit for bit)
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <string>
inline void reference(const float* data, long long n, double* sum, float* mn, float* mx, unsigned int* hist) {
    double s = 0;
    float lo = data[0], hi = data[0];
    for (int b = 0; b < 256; ++b) hist[b] = 0;
    for (long long i = 0; i < n; ++i) {
        float x = data[i];
        s += x;
        lo = std::min(lo, x);
        hi = std::max(hi, x);
        int b = (int)(x * 256.0f);
        hist[b > 255 ? 255 : b]++;
    }
    *sum = s; *mn = lo; *mx = hi;
}
