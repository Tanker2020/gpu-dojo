// Puzzle 03 — Guards
//
// Add 10 to every element of `a`, but this time the harness launches MORE threads
// than there are elements: <<<1, threads>>> with threads > size.
// Threads that have no element must not read or write anything.

__global__ void add_ten_guarded(float* out, const float* a, int size) {
    // FILL ME IN (roughly 3 lines)
}
