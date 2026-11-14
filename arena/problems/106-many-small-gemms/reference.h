// CPU reference for 106: count independent small products C_i = A_i (M x K) * B_i (K x N), row-major, packed back to back.
// dims = {M0, K0, N0, M1, K1, N1, ...}.  Matrix i starts at the sum of the sizes of all earlier matrices.
// The tests use small integer-valued floats, so every sum is exact in float and the order of summation does not matter.
#include <cstddef>
inline void reference(const float* A, const float* B, float* C, const int* dims, int count) {
    size_t oa = 0, ob = 0, oc = 0;
    for (int i = 0; i < count; ++i) {
        int M = dims[3 * i], K = dims[3 * i + 1], N = dims[3 * i + 2];
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c) {
                float s = 0;
                for (int k = 0; k < K; ++k) s += A[oa + (size_t)r * K + k] * B[ob + (size_t)k * N + c];
                C[oc + (size_t)r * N + c] = s;
            }
        oa += (size_t)M * K; ob += (size_t)K * N; oc += (size_t)M * N;
    }
}
