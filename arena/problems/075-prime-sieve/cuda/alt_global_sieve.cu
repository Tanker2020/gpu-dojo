#include <cuda_runtime.h>
#include <cstdint>

// The textbook sieve straight in global memory: set all flags, let one block per base prime cross off its multiples from p*p
// to N (byte stores of 0: when two primes hit the same byte they store the same value), then count. Correct and simple, but
// every prime sweeps the whole array: ~N ln ln N scattered byte writes against DRAM instead of work done inside 32 KB tiles.
__global__ void base_primes(int R, int* list, int* nlist) {
    for (int n = 2 + threadIdx.x; n <= R; n += blockDim.x) {
        bool prime = true;
        for (int d = 2; d * d <= n; ++d) if (n % d == 0) { prime = false; break; }
        if (prime) list[atomicAdd(nlist, 1)] = n;
    }
}
__global__ void cross_off(uint8_t* is_prime, const int* list, const int* nlist, int N) {
    if (blockIdx.x >= *nlist) return;
    int p = list[blockIdx.x];
    for (long long m = (long long)p * p + (long long)threadIdx.x * p; m <= N; m += (long long)blockDim.x * p) is_prime[m] = 0;
}
__global__ void count_kernel(const uint8_t* is_prime, int* count, int N) {
    __shared__ int warp_cnt[8];
    int local = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i <= N; i += (long long)gridDim.x * blockDim.x) local += is_prime[i];
    for (int o = 16; o > 0; o >>= 1) local += __shfl_xor_sync(0xffffffffu, local, o);
    if ((threadIdx.x & 31) == 0) warp_cnt[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = 0;
        for (int i = 0; i < 8; ++i) t += warp_cnt[i];
        atomicAdd(count, t);
    }
}

void solve(uint8_t* is_prime, int* count, int N) {
    static int* scratch = nullptr;
    if (!scratch) cudaMalloc(&scratch, 2048 * sizeof(int));
    int R = 0;
    while ((long long)(R + 1) * (R + 1) <= N) ++R;
    cudaMemset(scratch, 0, sizeof(int));
    cudaMemset(count, 0, sizeof(int));
    cudaMemset(is_prime, 1, (size_t)N + 1);
    cudaMemset(is_prime, 0, 1);
    if (N >= 1) cudaMemset(is_prime + 1, 0, 1);
    if (R >= 2) {
        base_primes<<<1, 1024>>>(R, scratch + 1, scratch);
        cross_off<<<1229, 256>>>(is_prime, scratch + 1, scratch, N);
    }
    count_kernel<<<264, 256>>>(is_prime, count, N);
}
