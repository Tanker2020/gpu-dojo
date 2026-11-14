// CPU reference: C = A + B for M x N row-major matrices
inline void reference(const float* A, const float* B, float* C, int M, int N) {
    for (long long i = 0; i < (long long)M * N; ++i) C[i] = A[i] + B[i];
}
