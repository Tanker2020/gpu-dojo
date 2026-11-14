#include <cuda_runtime.h>

// Label propagation: every vertex starts with its own number as its label; in every round each edge pushes the smaller of its two
// end labels onto the larger one (atomicMin), until a round changes nothing. The host reads a "changed" flag after every round.
// A component of diameter d needs about d rounds (a path of n vertices: about n rounds).
__global__ void init(int* labels, int V) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) labels[v] = v;
}
__global__ void propagate(const int* eu, const int* ev, int* labels, int E, int* changed) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    int u = eu[e], v = ev[e];
    int a = labels[u], b = labels[v];
    if (a < b) { atomicMin(&labels[v], a); *changed = 1; }
    else if (b < a) { atomicMin(&labels[u], b); *changed = 1; }
}

void solve(const int* eu, const int* ev, int* labels, int V, int E) {
    init<<<(V + 255) / 256, 256>>>(labels, V);
    if (E == 0) return;
    int* changed;
    cudaMalloc(&changed, sizeof(int));
    for (;;) {
        cudaMemset(changed, 0, sizeof(int));
        propagate<<<(E + 255) / 256, 256>>>(eu, ev, labels, E, changed);
        int h = 0;
        cudaMemcpy(&h, changed, sizeof(int), cudaMemcpyDeviceToHost);
        if (!h) break;
    }
    cudaFree(changed);
}
