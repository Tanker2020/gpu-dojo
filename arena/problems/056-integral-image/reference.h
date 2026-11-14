// CPU reference: 2D inclusive scan in double.
inline void reference(const float* in, float* out, int H, int W) {
    std::vector<double> col(W, 0.0);
    for (int y = 0; y < H; ++y) {
        double row = 0;
        for (int x = 0; x < W; ++x) {
            row += in[(size_t)y * W + x];
            col[x] += row;
            out[(size_t)y * W + x] = (float)col[x];
        }
    }
}
