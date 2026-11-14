// CPU reference for 101: C = A + B, in float (same operation as the GPU, so the result is exact).
inline void reference(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) C[i] = A[i] + B[i];
}
