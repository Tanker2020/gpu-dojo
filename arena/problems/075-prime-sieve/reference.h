// CPU reference: sieve of Eratosthenes.
inline void reference(uint8_t* is_prime, int* count, int N) {
    for (int i = 0; i <= N; ++i) is_prime[i] = i >= 2;
    for (long long p = 2; p * p <= N; ++p)
        if (is_prime[p]) for (long long m = p * p; m <= N; m += p) is_prime[m] = 0;
    int c = 0;
    for (int i = 0; i <= N; ++i) c += is_prime[i];
    count[0] = c;
}
