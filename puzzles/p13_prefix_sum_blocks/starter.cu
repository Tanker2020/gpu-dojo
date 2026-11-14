// Puzzle 13 — Prefix Sum Across Blocks
//
// Inclusive scan of an array that spans many blocks, built from two kernels.
//
//   scan_blocks : every block scans its own TPB-sized chunk of `a` into `out`.
//                 If block_sums != nullptr, it also stores the chunk's total in
//                 block_sums[blockIdx.x]. Elements past `size` count as 0.
//   add_offsets : block b > 0 adds scanned_sums[b - 1] to every element of its
//                 chunk of `out`. (scanned_sums is the inclusive scan of the totals.)
//
// The harness runs:  scan_blocks<<<nb, TPB>>>(out, a, sums, size);
//   and if nb > 1:   scan_blocks<<<1, TPB>>>(sums_scan, sums, nullptr, nb);
//                    add_offsets<<<nb, TPB>>>(out, sums_scan, size);
// with nb = ceil(size / TPB) <= 256.
//
// TPB (threads per block) is defined by the harness as 256. Do not redefine it.

__global__ void scan_blocks(float* out, const float* a, float* block_sums, int size) {
    // FILL ME IN (roughly 20 lines)
}

__global__ void add_offsets(float* out, const float* scanned_sums, int size) {
    // FILL ME IN (roughly 5 lines)
}
