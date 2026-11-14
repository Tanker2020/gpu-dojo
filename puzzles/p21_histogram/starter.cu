// Puzzle 21 — Histogram
//
// Count how many times each byte value 0..255 occurs in `data` (`size` bytes).
// `bins` has 256 unsigned ints and is zeroed by the harness before the launch: add to it.
//
// Launch: block 256 threads, grid = min(ceil(size / 256), 512) blocks, so for big inputs each
// thread must handle several elements (a grid-stride loop).
//
// Goal: correct first, then fast. Counting straight into the global `bins` works; counting into a
// private per-block copy in shared memory first is much better when many threads hit the same value.

__global__ void histogram(unsigned int* bins, const unsigned char* data, int size) {
    // FILL ME IN (roughly 15 lines)
}
