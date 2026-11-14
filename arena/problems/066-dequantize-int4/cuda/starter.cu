#include <cuda_runtime.h>
#include <cstdint>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// packed: (N + 1) / 2 bytes. Element i is the LOW nibble of packed[i / 2] when i is even, the HIGH nibble when i is odd.
// scales: (N + G - 1) / G floats, one per group of G consecutive elements.
//   out[i] = ((int)nibble(i) - 8) * scales[i / G]
void solve(const uint8_t* packed, const float* scales, float* out, int N, int G) {
    // TODO: launch your kernel(s)
}
