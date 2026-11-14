// CPU reference: the exact histogram.
inline void reference(const int* input, int* hist, int N, int B) {
    for (int b = 0; b < B; ++b) hist[b] = 0;
    for (int i = 0; i < N; ++i) hist[input[i]]++;
}
