// CPU reference: causal linear attention with the feature map phi(x) = elu(x) + 1, in double precision, evaluated
// with the O(S d^2) recurrence (mathematically identical to the O(S^2) definition):
//   state[a][b] = sum_{j<=i} phi(K[j][a]) V[j][b],   z[a] = sum_{j<=i} phi(K[j][a])
//   out[i][b]   = sum_a phi(Q[i][a]) state[a][b] / (sum_a phi(Q[i][a]) z[a] + 1e-6)
inline double phi_ref(double x) { return x > 0 ? x + 1.0 : std::exp(x); }
inline void reference(const float* Q, const float* K, const float* V, float* output, int H, int S, int d) {
    std::vector<double> st((size_t)d * d), z(d), fk(d), fq(d), num(d);
    for (int h = 0; h < H; ++h) {
        size_t base = (size_t)h * S * d;
        std::fill(st.begin(), st.end(), 0.0);
        std::fill(z.begin(), z.end(), 0.0);
        for (int i = 0; i < S; ++i) {
            for (int a = 0; a < d; ++a) { fk[a] = phi_ref(K[base + (size_t)i * d + a]); fq[a] = phi_ref(Q[base + (size_t)i * d + a]); }
            for (int a = 0; a < d; ++a) {
                z[a] += fk[a];
                for (int b = 0; b < d; ++b) st[(size_t)a * d + b] += fk[a] * (double)V[base + (size_t)i * d + b];
            }
            std::fill(num.begin(), num.end(), 0.0);
            double den = 1e-6;
            for (int a = 0; a < d; ++a) {
                den += fq[a] * z[a];
                for (int b = 0; b < d; ++b) num[b] += fq[a] * st[(size_t)a * d + b];
            }
            for (int b = 0; b < d; ++b) output[base + (size_t)i * d + b] = (float)(num[b] / den);
        }
    }
}
