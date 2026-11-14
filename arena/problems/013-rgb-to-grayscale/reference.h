// CPU reference: gray = 0.299 R + 0.587 G + 0.114 B for interleaved RGB floats
inline void reference(const float* rgb, float* gray, int H, int W) {
    for (long long p = 0; p < (long long)H * W; ++p)
        gray[p] = (float)(0.299 * rgb[3 * p] + 0.587 * rgb[3 * p + 1] + 0.114 * rgb[3 * p + 2]);
}
