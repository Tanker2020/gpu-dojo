#include <cuda_runtime.h>
#include <cstddef>

// A paged KV cache for LLM decoding. All arrays you receive are HOST pointers.
//
//   kv_create(num_pages, page_size, heads, dim)
//        The cache: num_pages pages of page_size tokens. Each token stores, per head, a key and a value vector of `dim` floats.
//        1 <= heads <= 32, 1 <= dim <= 128. Allocate the pool here, once; this is the whole device budget.
//   kv_append(kv, seq, k, v, tokens) -> int
//        Appends `tokens` tokens to sequence `seq` (created on first use). k and v: tokens x heads x dim floats, row-major
//        (token, head, dim). A sequence of L tokens occupies ceil(L / page_size) pages. If the free pages cannot hold the new
//        tokens, NOTHING is changed and 0 is returned; otherwise `tokens` is returned. tokens = 0 does nothing and returns 0.
//   kv_free_seq(kv, seq)       releases the sequence's pages (unknown seq: no-op). The id may be used again afterwards.
//   kv_free_pages(kv) -> int   the number of free pages.
//   kv_attend(kv, seq, q, out)
//        q and out: heads x dim floats. out[h] = sum_t softmax_t( q[h] . k[t][h] / sqrt(dim) ) * v[t][h] over ALL cached tokens
//        of the sequence. An unknown or empty sequence gives zeros. Synchronous.
//   kv_destroy(kv)
//
// Budget: tokens cross PCIe once (appended once, never re-sent), device memory = the pool plus small scratch, a bounded number of
// cudaMalloc calls, freed pages are reused.
struct KV {
    // TODO
};

KV* kv_create(int num_pages, int page_size, int heads, int dim) {
    // TODO
    return new KV;
}

int kv_append(KV* kv, int seq, const float* h_k, const float* h_v, int tokens) {
    // TODO
    return 0;
}

void kv_free_seq(KV* kv, int seq) {
    // TODO
}

int kv_free_pages(KV* kv) {
    // TODO
    return 0;
}

void kv_attend(KV* kv, int seq, const float* h_q, float* h_out) {
    // TODO
}

void kv_destroy(KV* kv) {
    delete kv;
}
