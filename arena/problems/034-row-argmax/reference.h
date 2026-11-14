// CPU reference: per row, the first index of the maximum (strict > keeps the first among ties).
inline void reference(const float* input, int* output, int M, int N) {
    for (int r = 0; r < M; ++r) {
        const float* row = input + (size_t)r * N;
        int best = 0;
        for (int j = 1; j < N; ++j)
            if (row[j] > row[best]) best = j;
        output[r] = best;
    }
}
