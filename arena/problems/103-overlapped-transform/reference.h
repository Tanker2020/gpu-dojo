// CPU reference for 103: `rounds` rounds of a 32-bit integer mixing step applied to every element (exact).
#include <cstdint>
#include <cstddef>
inline uint32_t mix_rounds(uint32_t x, int rounds) {
    for (int r = 0; r < rounds; ++r) {
        x ^= x >> 16;
        x *= 0x45d9f3bu;
        x ^= x >> 13;
        x += 0x9e3779b9u;
    }
    return x;
}
inline void reference(const uint32_t* in, uint32_t* out, long long n, int rounds) {
    for (long long i = 0; i < n; ++i) out[i] = mix_rounds(in[i], rounds);
}
