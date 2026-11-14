#include <cuda_runtime.h>
#include <cstddef>

// A vector index for nearest-neighbour search by inner product. All arrays you receive are HOST pointers.
//
//   index_create(dim)                   1 <= dim <= 128.
//   index_add(x, vecs, ids, n)          n vectors (row-major, n x dim floats) with n distinct non-negative ids. An id that is
//                                       already in the index is REPLACED by the new vector.
//   index_remove(x, ids, n)             remove the ids; ids that are not in the index are ignored.
//   index_size(x)                       number of vectors currently in the index.
//   index_search(x, queries, q, k, out_ids, out_scores)
//                                       for each of the q queries (row-major q x dim): the k vectors with the largest inner
//                                       product, best first; equal scores: the LOWER id first. out_ids/out_scores have
//                                       q * k entries (query-major). If fewer than k vectors exist, the missing entries are
//                                       id = -1, score = 0.
//   index_destroy(x)
//
// The judge's vectors hold small integers, so inner products are exact in float. Budget: every vector crosses PCIe once
// (when added), the index is never uploaded again for a search, memory is bounded when vectors come and go.
struct Index {
    // TODO
};

Index* index_create(int dim) {
    // TODO
    return new Index;
}

void index_add(Index* x, const float* h_vecs, const int* h_ids, int n) {
    // TODO
}

void index_remove(Index* x, const int* h_ids, int n) {
    // TODO
}

int index_size(Index* x) {
    // TODO
    return 0;
}

void index_search(Index* x, const float* h_queries, int q, int k, int* h_out_ids, float* h_out_scores) {
    // TODO
}

void index_destroy(Index* x) {
    delete x;
}
