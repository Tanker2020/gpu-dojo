// CPU reference: max pooling; padding is ignored (acts as -infinity).
inline void reference(const float* input, float* out, int N, int C, int H, int W, int K, int S, int P) {
    int OH = (H + 2 * P - K) / S + 1, OW = (W + 2 * P - K) / S + 1;
    for (int pl = 0; pl < N * C; ++pl)
        for (int i = 0; i < OH; ++i)
            for (int j = 0; j < OW; ++j) {
                float best = -INFINITY;
                for (int y = i * S - P; y < i * S - P + K; ++y)
                    for (int x = j * S - P; x < j * S - P + K; ++x)
                        if (y >= 0 && y < H && x >= 0 && x < W) best = std::max(best, input[((size_t)pl * H + y) * W + x]);
                out[((size_t)pl * OH + i) * OW + j] = best;
            }
}
