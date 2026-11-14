#include <cuda_runtime.h>

// Textbook Floyd-Warshall: for each pivot k one kernel, one thread per (i, j): D[i][j] = min(D[i][j], D[i][k] + D[k][j]).
// "No path" is INF = 1e9: INF + INF = 2e9 fits in an int; sums involving INF are ignored by an explicit test.
#define INF 1000000000

__global__ void relax_k(int* D, int V, int k) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= V) return;
    int dik = D[(size_t)i * V + k], dkj = D[(size_t)k * V + j];
    if (dik >= INF || dkj >= INF) return;
    int v = dik + dkj;
    if (v < D[(size_t)i * V + j]) D[(size_t)i * V + j] = v;
}

void solve(const int* W, int* D, int V) {
    cudaMemcpy(D, W, (size_t)V * V * sizeof(int), cudaMemcpyDeviceToDevice);
    dim3 grid((V + 255) / 256, V);
    for (int k = 0; k < V; ++k) relax_k<<<grid, 256>>>(D, V, k);
}
