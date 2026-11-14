#include <cuda_runtime.h>

// Union-find on the GPU (the idea of ECL-CC). parent[v] is a pointer toward a smaller vertex; a root points to itself. For every edge the two
// roots are found (walking up with "path halving": each step also redirects the visited vertex to its grandparent, which flattens the trees as a
// side effect), and the LARGER root is hooked under the smaller one with atomicCAS. If the CAS loses (the root got a parent in the meantime), the
// loser continues from the new parent. Because a parent is always smaller than its child, no cycle can form and the final root of a tree is the
// smallest vertex of the component. A last kernel (after the hooking kernel has finished) points every vertex directly at its root, walking up WITHOUT writing.
__device__ __forceinline__ int find_root(volatile int* parent, int x) {
    int p = parent[x];
    while (p != x) {
        int g = parent[p];
        if (g != p) parent[x] = g;          // path halving (a benign race: every value written is an ancestor of x); no write when p is the root
        x = g;
        p = parent[x];
    }
    return x;
}

__global__ void init(int* parent, int V) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) parent[v] = v;
}

__global__ void hook(const int* __restrict__ eu, const int* __restrict__ ev, int* parent, int E) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < E; e += gridDim.x * blockDim.x) {
        int a = find_root(parent, eu[e]), b = find_root(parent, ev[e]);
        while (a != b) {
            if (a < b) { int t = a; a = b; b = t; }          // now a > b: hook a under b
            int old = atomicCAS(&parent[a], a, b);
            if (old == a) break;                             // done: a is linked to b
            a = find_root(parent, old);                      // a was not a root any more: continue from its new parent
        }
    }
}

// Read-only walk: if flatten used find_root, a halving write of one thread (a stale ancestor) could land AFTER another thread has stored the final
// root in the same slot, and the label would be a non-root ancestor.
__global__ void flatten(int* parent, int V) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    volatile int* p = parent;
    int x = v;
    while (p[x] != x) x = p[x];
    parent[v] = x;
}

void solve(const int* eu, const int* ev, int* labels, int V, int E) {
    init<<<(V + 255) / 256, 256>>>(labels, V);
    if (E > 0) {
        int blocks = (E + 255) / 256;
        if (blocks > 66 * 16) blocks = 66 * 16;
        hook<<<blocks, 256>>>(eu, ev, labels, E);
    }
    flatten<<<(V + 255) / 256, 256>>>(labels, V);
}
