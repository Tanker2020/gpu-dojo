#include <cuda_runtime.h>
#include <cstddef>

// A priority queue on the GPU. All arrays you receive are HOST pointers.
//
//   pq_create()                      an empty queue.
//   pq_push(q, scores, ids, n)       add n items (score[i], id[i]). Ids are unique among the items currently in the queue (an id
//                                    may come back after it was popped). Scores are finite floats (never -0.0). n may be 0.
//   pq_pop_top(q, k, out_ids, out_scores)
//                                    removes the best min(k, size) items and writes them, best first, to out_ids / out_scores;
//                                    returns how many. "Best" = higher score first; equal scores: LOWER id first. 0 <= k <= 4096.
//   pq_size(q)                       items currently in the queue.
//   pq_destroy(q)
//
// Budget: only the pushed items cross PCIe upward and only the popped items come back; device memory proportional to the queue;
// a logarithmic number of cudaMalloc calls however many operations you receive.
struct PQ {
    // TODO
};

PQ* pq_create() {
    // TODO
    return new PQ;
}

void pq_push(PQ* q, const float* h_scores, const int* h_ids, int n) {
    // TODO
}

int pq_pop_top(PQ* q, int k, int* h_out_ids, float* h_out_scores) {
    // TODO
    return 0;
}

int pq_size(PQ* q) {
    // TODO
    return 0;
}

void pq_destroy(PQ* q) {
    delete q;
}
