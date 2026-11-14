#include <cuda_runtime.h>
#include <cstdint>

// TODO: kernel(s) that fold one chunk of the data into running totals that stay on the device.

// h_data: HOST pointer to PINNED memory, n floats in [0, 1]. The array can be larger than the device budget (128 MB).
// Outputs are HOST pointers: h_sum (1 double), h_min, h_max (1 float each), h_hist (256 unsigned ints).
// bin(x) = min(255, (int)(x * 256)).
void solve(const float* h_data, long long n, double* h_sum, float* h_min, float* h_max, unsigned int* h_hist) {
    // TODO: stream the data through the device in chunks
}
