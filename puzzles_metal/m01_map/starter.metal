// Puzzle M01 — Map
//
// Write a kernel that adds 10 to every element of `a` and stores the result in `out`.
// The harness dispatches exactly one thread per element.

#include <metal_stdlib>
using namespace metal;

kernel void add_ten(device float* out [[buffer(0)]],
                    const device float* a [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    // FILL ME IN (roughly 2 lines)
}
