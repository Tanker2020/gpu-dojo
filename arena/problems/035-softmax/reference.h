// CPU reference: numerically stable softmax in double precision.
inline void reference(const float* input, float* output, int N) {
    double m = input[0];
    for (int i = 1; i < N; ++i) m = std::max(m, (double)input[i]);
    double s = 0;
    for (int i = 0; i < N; ++i) s += std::exp((double)input[i] - m);
    for (int i = 0; i < N; ++i) output[i] = (float)(std::exp((double)input[i] - m) / s);
}
