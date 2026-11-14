// CPU reference: number of elements equal to K.
inline void reference(const int* data, int* count, int K, int N) {
    long long n = 0;
    for (int i = 0; i < N; ++i) n += (data[i] == K);
    count[0] = (int)n;
}
