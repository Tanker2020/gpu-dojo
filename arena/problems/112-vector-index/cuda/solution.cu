#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <climits>
#include <algorithm>
#include <unordered_map>
#include <vector>

// Vectors stay on the device in "slots": slot s holds vector d_vecs[s*dim .. s*dim+dim) and its id d_ids[s] (-1 = free slot).
// The host knows only id -> slot, and a list of free slots, so adds, replaces and removes are tiny uploads (the vector rows
// and a slot number per vector); freed slots are reused, so a long add/remove cycle keeps the memory bounded.
// Search processes the queries in tiles of 32: a tiled matrix product Q * V^T into a 32 x n score buffer, then a two-stage
// top-k (best k of every 2048-slot segment, then best k of all the segment winners).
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

// Stage 0: S[r][v] = <query q0+r, vector v> for r < QT, v < high; dead slots get -inf. 32 x 32 threads per block, the usual tiled product.
__global__ void k_scores(const float* Q, int q0, int nq, const float* V, const int* ids, int high, int dim, float* S) {
    __shared__ float sQ[QT][33], sV[32][33];
    int ty = threadIdx.y, tx = threadIdx.x, v0 = blockIdx.x * 32;
    float acc = 0.f;
    for (int d0 = 0; d0 < dim; d0 += 32) {
        int d = d0 + tx;
        sQ[ty][tx] = (q0 + ty < nq && d < dim) ? Q[(size_t)(q0 + ty) * dim + d] : 0.f;
        sV[ty][tx] = (v0 + ty < high && d < dim) ? V[(size_t)(v0 + ty) * dim + d] : 0.f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) acc += sQ[ty][kk] * sV[tx][kk];
        __syncthreads();
    }
    int v = v0 + tx;
    if (v < high) S[(size_t)ty * high + v] = ids[v] >= 0 ? acc : NEG_INF;
}

struct Best { float s; int id; };
__device__ inline bool better(const Best& a, const Best& b) { return a.s > b.s || (a.s == b.s && a.id < b.id); }
__device__ inline Best warp_best(Best b) {
    for (int off = 16; off > 0; off >>= 1) {
        Best o{__shfl_down_sync(0xffffffffu, b.s, off), __shfl_down_sync(0xffffffffu, b.id, off)};
        if (better(o, b)) b = o;
    }
    return b;
}
__device__ inline Best block_best(Best b, Best* sh) {                  // result valid in thread 0 (and broadcast through sh[0])
    b = warp_best(b);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sh[w] = b;
    __syncthreads();
    if (threadIdx.x < 32) {
        Best c = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : Best{NEG_INF, INT_MAX};
        c = warp_best(c);
        if (threadIdx.x == 0) sh[0] = c;
    }
    __syncthreads();
    Best r = sh[0];
    __syncthreads();
    return r;
}

// Stage 1: block (segment, row) selects the k best of its 2048 scores; every thread keeps 8 candidates in registers.
__global__ void k_seg_topk(const float* S, const int* ids, int high, int k, float* cs, int* ci, int nseg) {
    __shared__ Best sh[8];
    int row = blockIdx.y, seg = blockIdx.x;
    float sc[8]; int id[8];
    for (int j = 0; j < 8; ++j) {
        int v = seg * SEG + j * 256 + threadIdx.x;
        bool ok = v < high;
        sc[j] = ok ? S[(size_t)row * high + v] : NEG_INF;
        id[j] = ok ? ids[v] : INT_MAX;
        if (sc[j] <= -1e29f) id[j] = INT_MAX;                            // dead slot: never wins a tie-break
    }
    for (int r = 0; r < k; ++r) {
        Best mine{NEG_INF, INT_MAX};
        int mj = -1;
        for (int j = 0; j < 8; ++j)
            if (sc[j] > -1e29f) { Best c{sc[j], id[j]}; if (mj < 0 || better(c, mine)) { mine = c; mj = j; } }
        Best w = block_best(mine, sh);
        if (mj >= 0 && mine.s == w.s && mine.id == w.id) sc[mj] = NEG_INF, id[mj] = INT_MAX;   // my candidate won: remove it
        if (threadIdx.x == 0) {
            size_t o = ((size_t)row * nseg + seg) * k + r;
            cs[o] = w.s; ci[o] = w.s > -1e29f ? w.id : INT_MAX;
        }
    }
}
// Stage 2: block (row) selects the k best of the nseg*k stage-1 candidates and writes the answer (-1 / 0 for missing ones).
__global__ void k_final_topk(float* cs, int* ci, int ncand, int k, int* out_ids, float* out_scores, int row0) {
    __shared__ Best sh[8];
    int row = blockIdx.x;
    float* s = cs + (size_t)row * ncand;
    int* ii = ci + (size_t)row * ncand;
    for (int r = 0; r < k; ++r) {
        Best mine{NEG_INF, INT_MAX};
        int mi = -1;
        for (int i = threadIdx.x; i < ncand; i += blockDim.x) { Best c{s[i], ii[i]}; if (s[i] > -1e29f && (mi < 0 || better(c, mine))) { mine = c; mi = i; } }
        Best w = block_best(mine, sh);
        if (mi >= 0 && mine.s == w.s && mine.id == w.id) { s[mi] = NEG_INF; ii[mi] = INT_MAX; }
        if (threadIdx.x == 0) {
            bool have = w.s > -1e29f;
            out_ids[(size_t)(row0 + row) * k + r] = have ? w.id : -1;
            out_scores[(size_t)(row0 + row) * k + r] = have ? w.s : 0.f;
        }
        __syncthreads();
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
    int nseg = (high + SEG - 1) / SEG, ncand = nseg * k;
    // scratch layout: queries | out ids | out scores | scores (QT x high) | candidate scores | candidate ids
    size_t o_q = 0, o_oi = o_q + (size_t)q * dim * 4, o_os = o_oi + (size_t)q * k * 4, o_s = o_os + (size_t)q * k * 4;
    size_t o_cs = o_s + (size_t)QT * high * 4, o_ci = o_cs + (size_t)QT * ncand * 4, total = o_ci + (size_t)QT * ncand * 4;
    grow_bytes(&x->scratch, &x->scratch_bytes, total);
    char* b = x->scratch;
    float* d_q = (float*)(b + o_q); int* d_oi = (int*)(b + o_oi); float* d_os = (float*)(b + o_os);
    float* d_S = (float*)(b + o_s); float* d_cs = (float*)(b + o_cs); int* d_ci = (int*)(b + o_ci);
    cudaMemcpyAsync(d_q, h_queries, (size_t)q * dim * 4, cudaMemcpyHostToDevice);
    for (int q0 = 0; q0 < q; q0 += QT) {
        int rows = std::min(QT, q - q0);
        k_scores<<<(high + 31) / 32, dim3(32, 32)>>>(d_q, q0, q, x->d_vecs, x->d_ids, high, dim, d_S);
        k_seg_topk<<<dim3(nseg, rows), 256>>>(d_S, x->d_ids, high, k, d_cs, d_ci, nseg);
        k_final_topk<<<rows, 256>>>(d_cs, d_ci, ncand, k, d_oi, d_os, q0);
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
