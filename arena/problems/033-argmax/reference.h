// CPU reference: the first index of the maximum (ties -> smallest index). Strict > keeps the first.
inline void reference(const float* input, int* output, int N) {
    int best = 0;
    for (int i = 1; i < N; ++i)
        if (input[i] > input[best]) best = i;
    output[0] = best;
}
