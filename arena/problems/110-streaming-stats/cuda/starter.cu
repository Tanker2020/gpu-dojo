#include <cuda_runtime.h>
#include <cstddef>

// Streaming statistics over batches of floats that arrive from the host, one batch at a time.
//
//   stats_create(window)        a new, empty accumulator; `window` (1..1024) is how many of the most recent pushes the
//                               "recent" statistics cover.
//   stats_push(s, batch, n)     one more batch of n >= 0 floats (HOST pointer, valid only during the call). n = 0 is a
//                               valid, empty batch that still counts as a push for the window.
//   stats_query(s, all, recent) fills two arrays of 5 doubles each: {count, mean, variance, min, max} over ALL values
//                               ever pushed, and over the values of the last `window` pushes. variance = sum((x-mean)^2) / count.
//                               If there are no values, all five numbers are 0.
//   stats_destroy(s)
//
// Budget: every value crosses PCIe once, the raw data is NOT kept on the device, and the number of cudaMalloc calls must
// stay logarithmic in the largest batch.
struct Stats {
    // TODO: what state must survive between calls?
};

Stats* stats_create(int window) {
    // TODO
    return new Stats;
}

void stats_push(Stats* s, const float* h_batch, int n) {
    // TODO
}

void stats_query(Stats* s, double* all, double* recent) {
    // TODO
    for (int i = 0; i < 5; ++i) all[i] = recent[i] = 0;
}

void stats_destroy(Stats* s) {
    delete s;
}
