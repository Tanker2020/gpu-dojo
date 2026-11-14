// Host reference for 119: batch j is the circular window of `batch` samples starting at sample (j * batch) mod N.
#include <cstdint>
#include <vector>
struct RefLoader {
    const float* data; int N, sf, B;
    // writes batch j (B * sf floats) to out
    void batch(long long j, float* out) const {
        for (int i = 0; i < B; ++i) {
            long long s = (j * B + i) % N;
            for (int f = 0; f < sf; ++f) out[(size_t)i * sf + f] = data[(size_t)s * sf + f];
        }
    }
};
