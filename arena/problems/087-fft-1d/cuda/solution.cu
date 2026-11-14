#include <cuda_runtime.h>

// Forward FFT of N = 2^k complex numbers by "Stockham" passes with a LARGE radix: N = R1 * R2 * R3 with every R <= 256, so even
// N = 2^24 needs only 3 passes over the data (a radix-2 FFT needs 24). One pass is one kernel:
//   * a block owns C consecutive "columns" j. Column j reads R elements in[j + r * (N / R)], r = 0 .. R-1 (coalesced across the C
//     columns), multiplies element r by the twiddle exp(-2*pi*i * r * (j mod Ns) / (Ns * R)), performs an R-point FFT in shared
//     memory (radix-2 decimation in time, inputs placed in bit-reversed order, all C columns at once), and writes the R results to
//     out[(j / Ns) * Ns * R + (j mod Ns) + k * Ns] (k = 0 .. R-1). Ns is the product of the radices of the earlier passes.
//   * the Stockham index mapping makes input AND output natural order, so there is no bit-reversal pass.
// Twiddles come from sincospif (accurate), with arguments that are exact multiples of 1 / (Ns * R).
#define THREADS 256
#define TILE 4096                                  // R * C complex values (32 KB) per block

__device__ __forceinline__ float2 cmul(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

__global__ void __launch_bounds__(THREADS)
fft_pass(const float2* __restrict__ in, float2* __restrict__ out, int N, int logR, int Ns, int C) {
    __shared__ float2 buf[TILE];
    __shared__ float2 tw[128];
    const int R = 1 << logR, t = threadIdx.x;
    const int nR = N >> logR;                      // number of columns
    const int j0 = blockIdx.x * C;
    for (int m = t; m < R / 2; m += THREADS) { float s, c; sincospif(-2.0f * (float)m / (float)R, &s, &c); tw[m] = make_float2(c, s); }
    // load + twiddle, store bit-reversed along r
    for (int idx = t; idx < R * C; idx += THREADS) {
        int r = idx / C, c = idx % C;
        int j = j0 + c;
        float2 v = in[(size_t)j + (size_t)r * nR];
        if (Ns > 1) {
            int jm = j & (Ns - 1);
            float s, co;
            sincospif(-2.0f * (float)(r * jm) / (float)(Ns * R), &s, &co);
            v = cmul(v, make_float2(co, s));
        }
        int rr = __brev(r) >> (32 - logR);
        buf[rr * C + c] = v;
    }
    __syncthreads();
    // log2(R) radix-2 stages, all in shared memory
    const int nb = (R / 2) * C;
    for (int lh = 0; lh < logR; ++lh) {
        int h = 1 << lh;
        for (int bi = t; bi < nb; bi += THREADS) {
            int c = bi % C, bp = bi / C;
            int jj = bp & (h - 1);
            int i0 = ((bp >> lh) << (lh + 1)) + jj;
            float2 w = tw[jj << (logR - 1 - lh)];
            float2 a = buf[i0 * C + c], b = cmul(buf[(i0 + h) * C + c], w);
            buf[i0 * C + c] = make_float2(a.x + b.x, a.y + b.y);
            buf[(i0 + h) * C + c] = make_float2(a.x - b.x, a.y - b.y);
        }
        __syncthreads();
    }
    // store: consecutive threads write consecutive output addresses
    const int S = min(Ns, C);
    for (int a = t; a < R * C; a += THREADS) {
        int lo = a % S, rest = a / S;
        int k = rest % R, g = rest / R;
        int c = g * S + lo;
        int j = j0 + c;
        out[(size_t)(j / Ns) * Ns * R + (j & (Ns - 1)) + (size_t)k * Ns] = buf[k * C + c];
    }
}

void solve(const float* input, float* output, int N) {
    int lg = 0;
    while ((1 << lg) < N) ++lg;
    if (lg == 0) { cudaMemcpy(output, input, 8, cudaMemcpyDeviceToDevice); return; }
    int passes = (lg + 7) / 8;
    static float2* scratch = nullptr;
    static size_t cap = 0;
    if (passes > 1 && (size_t)N > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, (size_t)N * sizeof(float2));
        cap = N;
    }
    const float2* src = reinterpret_cast<const float2*>(input);
    int Ns = 1, left = lg;
    for (int p = 0; p < passes; ++p) {
        int bits = left / (passes - p) + ((left % (passes - p)) ? 1 : 0);   // spread the bits evenly, big radices first
        left -= bits;
        int R = 1 << bits;
        int C = TILE / R;
        if (C > N / R) C = N / R;
        float2* dst = ((passes - 1 - p) % 2 == 0) ? reinterpret_cast<float2*>(output) : scratch;
        fft_pass<<<(N / R) / C, THREADS>>>(src, dst, N, bits, Ns, C);
        src = dst;
        Ns *= R;
    }
}
