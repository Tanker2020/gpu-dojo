#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <climits>
#include <algorithm>
#include <unordered_map>
#include <vector>

// Design 1: the same slot storage (vectors resident on the device, nothing re-uploaded, freed slots reused), but the search
// is the direct translation of the definition: one thread per (vector, query) pair computes an inner product (uncoalesced
// row-major reads), then ONE THREAD per query scans its whole score row keeping a sorted list of the k best so far.
// Correct and within every limit; it leaves the memory system and most of the GPU underused (a 48-query search keeps only 48 threads busy in the selection).
// Vectors stay on the device in "slots": slot s holds vector d_vecs[s*dim .. s*dim+dim) and its id d_ids[s] (-1 = free slot).
// The host knows only id -> slot, and a list of free slots, so adds, replaces and removes are tiny uploads (the vector rows
// and a slot number per vector); freed slots are reused, so a long add/remove cycle keeps the memory bounded.
#define QT 32            // queries per tile
#define SEG 2048         // slots per segment in stage 1
#define NEG_INF (-1e30f)

struct Index {
    int dim;
    float* d_vecs = nullptr; int* d_ids = nullptr; int cap = 0;           // slot storage; capacity in slots (grows geometrically)
    int high = 0;                                                        // slots [0, high) have been used at some time
    std::unordered_map<int, int> slot_of;                                // id -> slot
    std::vector<int> free_slots;
    // staging: batch uploads
    char* stage = nullptr; size_t stage_bytes = 0;
    // search scratch: one buffer, re-partitioned on every search
    char* scratch = nullptr; size_t scratch_bytes = 0;
};

__global__ void k_scatter(float* vecs, int* ids, const float* src, const int* new_ids, const int* slots, int n, int dim) {
    int i = blockIdx.x;                                                  // one block per vector
    int s = slots[i];
    for (int d = threadIdx.x; d < dim; d += blockDim.x) vecs[(size_t)s * dim + d] = src[(size_t)i * dim + d];
    if (threadIdx.x == 0) ids[s] = new_ids[i];
}
__global__ void k_kill(int* ids, const int* slots, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[slots[i]] = -1;
}

// Straight from the definition. Scores: one thread per (vector, query) pair computes the dot product, reading the vector's row
// with stride `dim` (neighbouring threads touch different rows: uncoalesced). Selection: ONE THREAD per query scans the whole
// score row and keeps the k best so far in a small sorted array (insertion sort in local memory).
__global__ void k_score_all(const float* Q, int q0, int nq, const float* V, const int* ids, int high, int dim, float* S) {
    int v = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (v >= high || q0 + r >= nq) return;
    const float* q = Q + (size_t)(q0 + r) * dim;
    float acc = 0.f;
    for (int d = 0; d < dim; ++d) acc += q[d] * V[(size_t)v * dim + d];
    S[(size_t)r * high + v] = ids[v] >= 0 ? acc : NEG_INF;
}
__global__ void k_topk_thread(const float* S, const int* ids, int high, int k, int rows, int q0, int* out_ids, float* out_scores) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float bs[32]; int bi[32]; int cnt = 0;
    for (int v = 0; v < high; ++v) {
        float sc = S[(size_t)r * high + v];
        if (sc <= -1e29f) continue;
        int id = ids[v];
        if (cnt == k && !(sc > bs[k - 1] || (sc == bs[k - 1] && id < bi[k - 1]))) continue;
        int j = cnt < k ? cnt++ : k - 1;
        while (j > 0 && (sc > bs[j - 1] || (sc == bs[j - 1] && id < bi[j - 1]))) { bs[j] = bs[j - 1]; bi[j] = bi[j - 1]; --j; }
        bs[j] = sc; bi[j] = id;
    }
    for (int j = 0; j < k; ++j) {
        out_ids[(size_t)(q0 + r) * k + j] = j < cnt ? bi[j] : -1;
        out_scores[(size_t)(q0 + r) * k + j] = j < cnt ? bs[j] : 0.f;
    }
}

static void grow_bytes(char** p, size_t* cap, size_t need) {
    if (need <= *cap) return;
    size_t nc = std::max<size_t>({need, *cap * 2, 1 << 16});
    if (*p) cudaFree(*p);
    cudaMalloc(p, nc);
    *cap = nc;
}
Index* index_create(int dim) { Index* x = new Index; x->dim = dim; return x; }

static void ensure_slots(Index* x, int need) {
    if (need <= x->cap) return;
    int nc = std::max({need, x->cap * 2, 1024});                       // geometric growth: O(log n) allocations
    float* nv; int* ni;
    cudaMalloc(&nv, (size_t)nc * x->dim * sizeof(float));
    cudaMalloc(&ni, (size_t)nc * sizeof(int));
    cudaMemset(ni, 0xFF, (size_t)nc * sizeof(int));                     // all slots free (id -1)
    if (x->cap) {                                                       // device-to-device copy: the data does not visit the host
        cudaMemcpy(nv, x->d_vecs, (size_t)x->cap * x->dim * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(ni, x->d_ids, (size_t)x->cap * sizeof(int), cudaMemcpyDeviceToDevice);
        cudaFree(x->d_vecs); cudaFree(x->d_ids);
    }
    x->d_vecs = nv; x->d_ids = ni; x->cap = nc;
}

void index_add(Index* x, const float* h_vecs, const int* h_ids, int n) {
    if (n <= 0) return;
    std::vector<int> slots(n);
    for (int i = 0; i < n; ++i) {
        auto it = x->slot_of.find(h_ids[i]);
        if (it != x->slot_of.end()) { slots[i] = it->second; continue; }  // existing id: replace in place
        int s;
        if (!x->free_slots.empty()) { s = x->free_slots.back(); x->free_slots.pop_back(); } else s = x->high++;
        x->slot_of[h_ids[i]] = s; slots[i] = s;
    }
    ensure_slots(x, x->high);
    size_t vb = (size_t)n * x->dim * 4;
    grow_bytes(&x->stage, &x->stage_bytes, vb + 8 * (size_t)n);
    float* d_src = (float*)x->stage; int* d_ids = (int*)(x->stage + vb); int* d_slots = d_ids + n;
    cudaMemcpyAsync(d_src, h_vecs, vb, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(d_ids, h_ids, (size_t)n * 4, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(d_slots, slots.data(), (size_t)n * 4, cudaMemcpyHostToDevice);
    k_scatter<<<n, 128>>>(x->d_vecs, x->d_ids, d_src, d_ids, d_slots, n, x->dim);   // rows land in their slots
    cudaStreamSynchronize(0);                                            // `slots` lives on this function's stack
}

void index_remove(Index* x, const int* h_ids, int n) {
    std::vector<int> slots;
    for (int i = 0; i < n; ++i) {
        auto it = x->slot_of.find(h_ids[i]);
        if (it == x->slot_of.end()) continue;                            // absent (or repeated) id
        slots.push_back(it->second); x->free_slots.push_back(it->second); x->slot_of.erase(it);
    }
    if (slots.empty()) return;
    grow_bytes(&x->stage, &x->stage_bytes, slots.size() * 4);
    cudaMemcpy(x->stage, slots.data(), slots.size() * 4, cudaMemcpyHostToDevice);
    k_kill<<<(int)(slots.size() + 255) / 256, 256>>>(x->d_ids, (int*)x->stage, (int)slots.size());   // marks the slots free; the rows stay
}

int index_size(Index* x) { return (int)x->slot_of.size(); }

void index_search(Index* x, const float* h_queries, int q, int k, int* h_out_ids, float* h_out_scores) {
    if (q <= 0 || k <= 0) return;
    int high = x->high, dim = x->dim;
    if (high == 0) { for (int i = 0; i < q * k; ++i) { h_out_ids[i] = -1; h_out_scores[i] = 0.f; } return; }
    size_t o_oi = (size_t)q * dim * 4, o_os = o_oi + (size_t)q * k * 4, o_s = o_os + (size_t)q * k * 4, total = o_s + (size_t)QT * high * 4;
    grow_bytes(&x->scratch, &x->scratch_bytes, total);
    char* b = x->scratch;
    float* d_q = (float*)b; int* d_oi = (int*)(b + o_oi); float* d_os = (float*)(b + o_os); float* d_S = (float*)(b + o_s);
    cudaMemcpy(d_q, h_queries, (size_t)q * dim * 4, cudaMemcpyHostToDevice);
    for (int q0 = 0; q0 < q; q0 += QT) {                                 // tiles of 32 queries keep the score matrix small
        int rows = std::min(QT, q - q0);
        k_score_all<<<dim3((high + 255) / 256, rows), 256>>>(d_q, q0, q, x->d_vecs, x->d_ids, high, dim, d_S);
        k_topk_thread<<<1, 32>>>(d_S, x->d_ids, high, k, rows, q0, d_oi, d_os);
    }
    cudaMemcpy(h_out_ids, d_oi, (size_t)q * k * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_scores, d_os, (size_t)q * k * 4, cudaMemcpyDeviceToHost);
}

void index_destroy(Index* x) {
    if (!x) return;
    if (x->d_vecs) cudaFree(x->d_vecs);
    if (x->d_ids) cudaFree(x->d_ids);
    if (x->stage) cudaFree(x->stage);
    if (x->scratch) cudaFree(x->scratch);
    delete x;
}
