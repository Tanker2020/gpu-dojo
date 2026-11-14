// CPU reference: valid cross-correlation in double precision.
inline void reference(const float* input, const float* kernel, float* out, int N, int K) {
    for (int i = 0; i + K <= N; ++i) {
        double s = 0.0;
        for (int j = 0; j < K; ++j) s += (double)input[i + j] * kernel[j];
        out[i] = (float)s;
    }
}
