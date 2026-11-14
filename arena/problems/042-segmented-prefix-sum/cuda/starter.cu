#include <cuda_runtime.h>
#include <cstdint>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// values: N floats, flags: N bytes (non-zero = a new segment starts at this index; index 0 always starts one),
// output: N floats. All device pointers.
void solve(const float* values, const uint8_t* flags, float* output, int N) {
    // TODO: launch your kernel(s)
}
