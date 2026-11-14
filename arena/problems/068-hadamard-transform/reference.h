// CPU reference: fast Walsh-Hadamard transform per row (Sylvester / natural order, unnormalized), in double.
inline void reference(const float* x, float* y, int M, int n) {
    std::vector<double> t(n);
    for (int r = 0; r < M; ++r) {
        for (int i = 0; i < n; ++i) t[i] = x[(size_t)r * n + i];
        for (int h = 1; h < n; h <<= 1)
            for (int i = 0; i < n; i += 2 * h)
                for (int j = i; j < i + h; ++j) { double a = t[j], b = t[j + h]; t[j] = a + b; t[j + h] = a - b; }
        for (int i = 0; i < n; ++i) y[(size_t)r * n + i] = (float)t[i];
    }
}
