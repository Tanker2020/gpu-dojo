#include <cuda_runtime.h>
#include <math.h>

// Selective scan = for every (batch, channel, state) a first-order linear recurrence h_t = a_t * h_{t-1} + b_t along the sequence, plus a
// sum over the states for the output.  Two sources of parallelism: across (batch, channel) -- always -- and along the sequence -- needed when
// batch * dim is small.  A recurrence over a chunk of the sequence is an affine map h -> P * h + L, with P = exp(A * (sum of delta over the chunk))
// (a product of exponentials is the exponential of the sum) and L the end state when the chunk starts from 0.  So:
//   1. chunk summaries: every (batch, chunk, channel) computes sum(delta) and L for its chunk (starting from 0), in parallel;
//   2. carry: a tiny kernel runs the recurrence over the chunks (C steps) and gives the start state of every chunk;
//   3. outputs: every chunk is run again from its true start state and writes y.
// THIS VERSION NEVER SPLITS THE SEQUENCE: it is the same staged, register-resident kernel as the solution, but with one chunk per channel it
// can only use batch * dim / 128 blocks, which is a tiny fraction of the GPU for long sequences with few channels.
// A block of BD = 128 channels stages TT = 16 time steps of u, delta (coalesced across channels) and of B, C (shared by all channels) in shared
// memory (so that all the loads of a tile are in flight together), then each thread runs the TT steps on its own channel with the NS states
// in registers and stores y directly (consecutive threads write consecutive channels).
#define BD 128
#define TT 16

template <int NS, int MODE>   // MODE 0: write y;  MODE 1: write the chunk summary (end state from 0, sum of delta)
__global__ void __launch_bounds__(BD)
scan_kernel(const float* __restrict__ u, const float* __restrict__ delta, const float* __restrict__ A, const float* __restrict__ Bm,
            const float* __restrict__ Cm, const float* __restrict__ Dskip, float* __restrict__ y, const float* __restrict__ hin,
            float* __restrict__ hloc, float* __restrict__ sumD, int seq, int dim, int ns, int chunk_len, int C) {
    __shared__ float su[TT][BD], sd[TT][BD];
    __shared__ float sB[TT][NS], sC[TT][NS];
    const int tid = threadIdx.x, c = blockIdx.y, b = blockIdx.z;
    const int d = blockIdx.x * BD + tid;
    float a[NS], h[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        a[s] = (d < dim && s < ns) ? A[(size_t)d * ns + s] * 1.4426950408889634f : 0.f;      // pre-multiplied by log2(e): exp(x) = exp2(x * log2 e)
        h[s] = (hin != nullptr && d < dim && s < ns) ? hin[(((size_t)b * C + c) * dim + d) * ns + s] : 0.f;
    }
    const float dsk = (MODE == 0 && d < dim) ? Dskip[d] : 0.f;
    float dsum = 0.f;
    const int t0 = c * chunk_len, t1 = min(seq, t0 + chunk_len);
    for (int tb = t0; tb < t1; tb += TT) {
        const int n = min(TT, t1 - tb);
        __syncthreads();
        for (int idx = tid; idx < n * BD; idx += BD) {
            const int r = idx / BD, col = idx % BD, gd = blockIdx.x * BD + col;
            const size_t g = ((size_t)b * seq + tb + r) * dim + gd;
            su[r][col] = gd < dim ? u[g] : 0.f;
            sd[r][col] = gd < dim ? delta[g] : 0.f;
        }
        for (int idx = tid; idx < n * NS; idx += BD) {
            const int r = idx / NS, s = idx % NS;
            const size_t g = ((size_t)b * seq + tb + r) * ns + s;
            sB[r][s] = s < ns ? Bm[g] : 0.f;
            sC[r][s] = (MODE == 0 && s < ns) ? Cm[g] : 0.f;
        }
        __syncthreads();
        for (int r = 0; r < n; ++r) {
            const float dl = sd[r][tid], uu = su[r][tid], dbu = dl * uu;
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                h[s] = exp2f(dl * a[s]) * h[s] + dbu * sB[r][s];
                if (MODE == 0) acc = fmaf(sC[r][s], h[s], acc);
            }
            if (MODE == 0 && d < dim) y[((size_t)b * seq + tb + r) * dim + d] = fmaf(dsk, uu, acc);       // consecutive threads = consecutive channels: coalesced
            dsum += dl;
        }
    }
    if (MODE == 1 && d < dim) {
#pragma unroll
        for (int s = 0; s < NS; ++s) if (s < ns) hloc[(((size_t)b * C + c) * dim + d) * ns + s] = h[s];
        sumD[((size_t)b * C + c) * dim + d] = dsum;
    }
}

// start state of every chunk: hin[c] = state before chunk c; state = exp(A * sum(delta of chunk c)) * state + hloc[c]
__global__ void carry_kernel(const float* __restrict__ A, const float* __restrict__ hloc, const float* __restrict__ sumD, float* __restrict__ hin,
                             int batch, int dim, int ns, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * dim * ns) return;
    const int b = idx / (dim * ns), r = idx % (dim * ns), d = r / ns, s = r % ns;
    const float a = A[(size_t)d * ns + s] * 1.4426950408889634f;
    float state = 0.f;
    for (int c = 0; c < C; ++c) {
        const size_t k = (((size_t)b * C + c) * dim + d);
        hin[k * ns + s] = state;
        state = exp2f(a * sumD[k]) * state + hloc[k * ns + s];
    }
}

template <int NS>
static void run(const float* u, const float* delta, const float* A, const float* Bm, const float* Cm, const float* Dskip, float* y,
                int batch, int seq, int dim, int ns) {
    const int dblocks = (dim + BD - 1) / BD;
    int C = 1;
    const int base = batch * dblocks;                              // blocks available without splitting the sequence
    (void)base;                                                    // never split the sequence: one chunk per (batch, channel block)
    int chunk = (seq + C - 1) / C;
    chunk = (chunk + TT - 1) / TT * TT;
    if (chunk < 4 * TT) chunk = 4 * TT;
    C = (seq + chunk - 1) / chunk;
    if (C <= 1) {
        scan_kernel<NS, 0><<<dim3(dblocks, 1, batch), BD>>>(u, delta, A, Bm, Cm, Dskip, y, nullptr, nullptr, nullptr, seq, dim, ns, seq, 1);
        return;
    }
    float *hloc, *hin, *sumD;
    const size_t cells = (size_t)batch * C * dim;
    cudaMalloc(&hloc, cells * ns * sizeof(float));
    cudaMalloc(&hin, cells * ns * sizeof(float));
    cudaMalloc(&sumD, cells * sizeof(float));
    scan_kernel<NS, 1><<<dim3(dblocks, C, batch), BD>>>(u, delta, A, Bm, Cm, Dskip, y, nullptr, hloc, sumD, seq, dim, ns, chunk, C);
    const int total = batch * dim * ns;
    carry_kernel<<<(total + 127) / 128, 128>>>(A, hloc, sumD, hin, batch, dim, ns, C);
    scan_kernel<NS, 0><<<dim3(dblocks, C, batch), BD>>>(u, delta, A, Bm, Cm, Dskip, y, hin, nullptr, nullptr, seq, dim, ns, chunk, C);
    cudaFree(hloc);
    cudaFree(hin);
    cudaFree(sumD);
}

void solve(const float* u, const float* delta, const float* A, const float* Bm, const float* Cm, const float* Dskip, float* y,
           int batch, int seq, int dim, int nstate) {
    if (nstate <= 1) run<1>(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate);
    else if (nstate <= 2) run<2>(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate);
    else if (nstate <= 4) run<4>(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate);
    else if (nstate <= 8) run<8>(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate);
    else if (nstate <= 16) run<16>(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate);
    else if (nstate <= 32) run<32>(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate);
    else run<64>(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate);
}
