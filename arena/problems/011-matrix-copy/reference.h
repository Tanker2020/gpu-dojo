// CPU reference: copy an M x N row-major matrix
inline void reference(const float* input, float* output, int M, int N) {
    for (long long i = 0; i < (long long)M * N; ++i) output[i] = input[i];
}
