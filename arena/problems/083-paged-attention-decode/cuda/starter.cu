#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Decoding step of attention over a paged KV cache (all pointers are device pointers).
//   Q, output: [B][H][d]            K_cache, V_cache: [num_pages][page_size][H][d]
//   block_table: [B][max_pages] physical page of every logical page (-1 past the last used page)
//   seq_lens: [B] number of cached tokens per sequence (>= 1)
void solve(const float* Q, const float* K_cache, const float* V_cache, const int* block_table, const int* seq_lens,
           float* output, int B, int H, int d, int page_size, int max_pages, int num_pages) {
    // TODO: launch your kernel(s)
}
