#include <cuda_runtime.h>
#include <cstdint>

#define THREADS 256
#define SEG_BITS 262144                  // odd numbers per block
#define SEG_NUMS (2 * SEG_BITS)          // 524288 consecutive numbers per block
#define SEG_WORDS (SEG_BITS / 32)        // 8192 words = 32 KB of shared memory
#define SMALL 64                         // primes below this are crossed off by the whole block together
#define SMALL_PRIMES_MASK 0x28208a20a08a28a8ull   // bit p set for the odd primes 3 ... 61

// Segmented sieve of Eratosthenes, odd numbers only.
//  1. One block finds the "base primes" p <= sqrt(N) (at most 1229 of them) by trial division and stores them in a list.
//  2. Every block owns SEG_NUMS consecutive numbers. It keeps one BIT per odd number in shared memory (bit b <-> number
//     lo + 2b + 1), crosses off the odd multiples of every base prime starting at max(p*p, lo) (shared-memory atomicAnd, because
//     many primes hit the same word), then expands the bits into the output bytes with 8-byte stores and counts the survivors.
//  Small primes (p < 64) have thousands of multiples per segment, so ALL threads work on one small prime at a time (thread t
//  starts at its t-th multiple); large primes have few multiples, so each thread takes whole primes.
__global__ void base_primes(int R, int* list, int* nlist) {
    for (int n = 2 + threadIdx.x; n <= R; n += blockDim.x) {
        bool prime = true;
        for (int d = 2; d * d <= n; ++d) if (n % d == 0) { prime = false; break; }
        if (prime) list[atomicAdd(nlist, 1)] = n;
    }
}

__device__ __forceinline__ void cross_off(unsigned* bm, int b, int step, int lo, int N) {
    for (; b < SEG_BITS; b += step) {
        if (lo + 2 * b + 1 > N) break;
        atomicAnd(&bm[b >> 5], ~(1u << (b & 31)));
    }
}

__global__ void sieve_segments(uint8_t* __restrict__ is_prime, int* __restrict__ count, const int* __restrict__ list, const int* __restrict__ nlist, int N) {
    __shared__ unsigned bm[SEG_WORDS];
    __shared__ int warp_cnt[THREADS / 32];
    const int lo = blockIdx.x * SEG_NUMS;
    const int t = threadIdx.x;
    for (int w = t; w < SEG_WORDS; w += THREADS) bm[w] = 0xffffffffu;
    if (lo == 0 && t == 0) bm[0] &= ~1u;                     // 1 is not prime
    __syncthreads();

    const int np = *nlist;
    for (int i = t; i < np; i += THREADS) {                  // large primes: one thread each
        int p = list[i];
        if (p < SMALL) continue;
        int m = p * p;
        if (m < lo) { m = ((lo + p - 1) / p) * p; if (!(m & 1)) m += p; }
        cross_off(bm, (m - lo - 1) >> 1, p, lo, N);
    }
    for (int p = 3; p < SMALL; p += 2) {                     // small primes: the whole block, one prime at a time
        if (!((SMALL_PRIMES_MASK >> p) & 1ull)) continue;
        int m = p * p;
        if (m < lo) { m = ((lo + p - 1) / p) * p; if (!(m & 1)) m += p; }
        cross_off(bm, ((m - lo - 1) >> 1) + t * p, THREADS * p, lo, N);
    }
    __syncthreads();

    int local = 0;
    for (int g = t; g < SEG_NUMS / 8; g += THREADS) {        // 8 numbers = 4 odd bits per thread and iteration
        int n0 = lo + 8 * g;
        if (n0 > N) break;
        unsigned nib = (bm[(g * 4) >> 5] >> ((g * 4) & 31)) & 0xFu;
        if (n0 + 7 <= N) {
            unsigned long long v = ((unsigned long long)(nib & 1u) << 8) | ((unsigned long long)((nib >> 1) & 1u) << 24) |
                                   ((unsigned long long)((nib >> 2) & 1u) << 40) | ((unsigned long long)((nib >> 3) & 1u) << 56);
            int c = __popc(nib);
            if (n0 == 0) { v |= 1ull << 16; c += 1; }         // 2 is the only even prime
            *reinterpret_cast<unsigned long long*>(is_prime + n0) = v;
            local += c;
        } else {
            for (int k = 0; k < 8 && n0 + k <= N; ++k) {
                int n = n0 + k;
                int pr = (n == 2) || ((n & 1) && ((nib >> (k >> 1)) & 1u));
                is_prime[n] = (uint8_t)pr;
                local += pr;
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) local += __shfl_xor_sync(0xffffffffu, local, o);
    if ((t & 31) == 0) warp_cnt[t >> 5] = local;
    __syncthreads();
    if (t == 0) {
        int total = 0;
        for (int i = 0; i < THREADS / 32; ++i) total += warp_cnt[i];
        atomicAdd(count, total);
    }
}

void solve(uint8_t* is_prime, int* count, int N) {
    static int* scratch = nullptr;                           // [0] = number of base primes, then the list
    if (!scratch) cudaMalloc(&scratch, 2048 * sizeof(int));
    int R = 0;
    while ((long long)(R + 1) * (R + 1) <= N) ++R;           // floor(sqrt(N))
    cudaMemset(scratch, 0, sizeof(int));
    cudaMemset(count, 0, sizeof(int));
    if (R >= 2) base_primes<<<1, 1024>>>(R, scratch + 1, scratch);
    int blocks = (int)(((long long)N + 1 + SEG_NUMS - 1) / SEG_NUMS);
    sieve_segments<<<blocks, THREADS>>>(is_prime, count, scratch + 1, scratch, N);
}
