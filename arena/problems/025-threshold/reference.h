// CPU reference: out[i] = image[i] > T ? 255 : 0
inline void reference(const uint8_t* image, uint8_t* out, int T, int N) {
    for (int i = 0; i < N; ++i) out[i] = image[i] > T ? 255 : 0;
}
