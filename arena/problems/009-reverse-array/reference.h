// CPU reference: reverse the array in place
inline void reference(float* data, int N) {
    for (int i = 0, j = N - 1; i < j; ++i, --j) { float t = data[i]; data[i] = data[j]; data[j] = t; }
}
