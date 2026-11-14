#include <cuda_runtime.h>
#include <cstdint>

// Naive: one thread per SEGMENT. Every thread that sits on a head walks forward to the next head, summing.
// Correct, simple and no inter-thread cooperation, but the work is as unbalanced as the segment lengths: with
// random heads (mean length 128) the longest segment of 300,000 is ~1,500 elements, and a single segment of
// 40 million elements would keep ONE thread busy for the whole run. Each thread also reads with a stride.
__global__ void seg_scan_per_segment(const float* values, const uint8_t* flags, float* output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (i != 0 && !flags[i]) return;                 // not a head: no work
    float s = 0.0f;
    for (int j = i; j < N; ++j) {
        if (j != i && flags[j]) break;               // next segment starts here
        s += values[j];
        output[j] = s;
    }
}

void solve(const float* values, const uint8_t* flags, float* output, int N) {
    seg_scan_per_segment<<<(N + 255) / 256, 256>>>(values, flags, output, N);
}
