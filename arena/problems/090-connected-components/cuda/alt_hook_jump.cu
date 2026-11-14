#include <cuda_runtime.h>

// Shiloach-Vishkin style rounds. parent[v] <= v always and parent[v] is in the same component as v.
//   hook:  for every edge, give the larger of the two PARENTS' parent pointer the smaller parent value (atomicMin on parent[parent[x]]);
//   jump:  pointer jumping, parent[v] = parent[parent[v]], repeated until nothing changes (the trees become stars);
// repeated until a hook round changes nothing. The number of rounds is small (logarithmic in practice) because every round merges trees,
// but each round is several launches plus host round trips for the "changed" flags.
__global__ void init(int* p, int V) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) p[v] = v;
}
__global__ void hook(const int* eu, const int* ev, int* p, int E, int* changed) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    int pu = p[eu[e]], pv = p[ev[e]];
    if (pu == pv) return;
    if (pu < pv) { if (atomicMin(&p[pv], pu) > pu) *changed = 1; }
    else         { if (atomicMin(&p[pu], pv) > pv) *changed = 1; }
}
__global__ void jump(int* p, int V, int* changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    int a = p[v], b = p[a];
    if (a != b) { p[v] = b; *changed = 1; }
}

void solve(const int* eu, const int* ev, int* labels, int V, int E) {
    init<<<(V + 255) / 256, 256>>>(labels, V);
    if (E == 0) return;
    int* flag;
    cudaMalloc(&flag, sizeof(int));
    for (;;) {
        int h = 0;
        cudaMemset(flag, 0, sizeof(int));
        hook<<<(E + 255) / 256, 256>>>(eu, ev, labels, E, flag);
        cudaMemcpy(&h, flag, sizeof(int), cudaMemcpyDeviceToHost);
        if (!h) break;
        for (;;) {
            cudaMemset(flag, 0, sizeof(int));
            jump<<<(V + 255) / 256, 256>>>(labels, V, flag);
            cudaMemcpy(&h, flag, sizeof(int), cudaMemcpyDeviceToHost);
            if (!h) break;
        }
    }
    cudaFree(flag);
}
