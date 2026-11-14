// CPU reference: rotate-half RoPE in double.
inline void reference(const float* x, const int* pos, float* out, int S, int NH, int D, float base) {
    int half = D / 2;
    for (int s = 0; s < S; ++s)
        for (int h = 0; h < NH; ++h) {
            const float* in = x + ((size_t)s * NH + h) * D;
            float* o = out + ((size_t)s * NH + h) * D;
            for (int i = 0; i < half; ++i) {
                double theta = (double)pos[s] * std::pow((double)base, -2.0 * i / D);
                double c = std::cos(theta), sn = std::sin(theta);
                o[i] = (float)(in[i] * c - in[i + half] * sn);
                o[i + half] = (float)(in[i + half] * c + in[i] * sn);
            }
        }
}
