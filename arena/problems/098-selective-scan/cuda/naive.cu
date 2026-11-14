#include <cuda_runtime.h>
#include <math.h>

// The textbook kernel: one thread per (batch, channel) pair walks the whole sequence, keeping the nstate-vector of states in a local array.
#define MAXS 64
__global__ void scan_naive(const float* __restrict__ u, const float* __restrict__ delta, const float* __restrict__ A, const float* __restrict__ Bm,
                           const float* __restrict__ Cm, const float* __restrict__ Dskip, float* __restrict__ y, int batch, int seq, int dim, int nstate) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (d >= dim) return;
    float h[MAXS];
    for (int s = 0; s < nstate; ++s) h[s] = 0.f;
    for (int t = 0; t < seq; ++t) {
        const size_t i = ((size_t)b * seq + t) * dim + d, j = ((size_t)b * seq + t) * nstate;
        const float dl = delta[i], uu = u[i];
        float acc = Dskip[d] * uu;
        for (int s = 0; s < nstate; ++s) {
            h[s] = expf(dl * A[(size_t)d * nstate + s]) * h[s] + dl * Bm[j + s] * uu;
            acc += Cm[j + s] * h[s];
        }
        y[i] = acc;
    }
}
void solve(const float* u, const float* delta, const float* A, const float* Bm, const float* Cm, const float* Dskip, float* y,
           int batch, int seq, int dim, int nstate) {
    scan_naive<<<dim3((dim + 127) / 128, batch), 128>>>(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate);
}
