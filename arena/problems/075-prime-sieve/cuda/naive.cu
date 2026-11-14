#include <cuda_runtime.h>
#include <cstdint>

// Naive: one thread per number, trial division by every odd d with d*d <= n. About n^(1/2) / 2 divisions for every prime and
// for the many composites whose smallest factor is large: roughly 10^11 integer divisions for N = 10^8, and a warp has to wait
// for its slowest lane (one prime among 32 neighbours keeps all 32 lanes looping).
__global__ void trial_division(uint8_t* is_prime, int* count, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    bool prime = false;
    if (n <= N) {
        if (n == 2) prime = true;
        else if (n > 2 && (n & 1)) {
            prime = true;
            for (int d = 3; (long long)d * d <= n; d += 2) if (n % d == 0) { prime = false; break; }
        }
        is_prime[n] = prime;
    }
    unsigned ballot = __ballot_sync(0xffffffffu, prime);
    if ((threadIdx.x & 31) == 0 && ballot) atomicAdd(count, __popc(ballot));
}

void solve(uint8_t* is_prime, int* count, int N) {
    cudaMemset(count, 0, sizeof(int));
    trial_division<<<(N + 1 + 255) / 256, 256>>>(is_prime, count, N);
}
