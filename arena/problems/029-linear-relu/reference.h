// CPU reference: Y = relu(X W^T + bias) in double precision.
inline void reference(const float* X, const float* W, const float* bias, float* Y, int batch, int in_f, int out_f) {
    for (int b = 0; b < batch; ++b)
        for (int o = 0; o < out_f; ++o) {
            double s = bias[o];
            for (int k = 0; k < in_f; ++k) s += (double)X[(size_t)b * in_f + k] * W[(size_t)o * in_f + k];
            Y[(size_t)b * out_f + o] = (float)(s > 0.0 ? s : 0.0);
        }
}
