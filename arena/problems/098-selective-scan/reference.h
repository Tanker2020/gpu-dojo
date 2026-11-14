// CPU reference (double): the selective state-space scan of Mamba, without the gate.
// For every batch b, channel d and state s, along the sequence t = 0 .. seq-1, with h_{-1} = 0:
//     h_t[d][s] = exp(delta[b][t][d] * A[d][s]) * h_{t-1}[d][s] + delta[b][t][d] * Bm[b][t][s] * u[b][t][d]
//     y[b][t][d] = sum_s Cm[b][t][s] * h_t[d][s] + Dskip[d] * u[b][t][d]
// Layouts (row-major): u, delta, y: (batch, seq, dim); Bm, Cm: (batch, seq, nstate); A: (dim, nstate); Dskip: dim.
inline void reference(const float* u, const float* delta, const float* A, const float* Bm, const float* Cm, const float* Dskip, float* y,
                      int batch, int seq, int dim, int nstate) {
    std::vector<double> h(nstate);
    for (int b = 0; b < batch; ++b)
        for (int d = 0; d < dim; ++d) {
            for (int s = 0; s < nstate; ++s) h[s] = 0.0;
            for (int t = 0; t < seq; ++t) {
                const size_t i = ((size_t)b * seq + t) * dim + d, j = ((size_t)b * seq + t) * nstate;
                const double dl = delta[i], uu = u[i];
                double acc = (double)Dskip[d] * uu;
                for (int s = 0; s < nstate; ++s) {
                    h[s] = std::exp(dl * (double)A[(size_t)d * nstate + s]) * h[s] + dl * (double)Bm[j + s] * uu;
                    acc += (double)Cm[j + s] * h[s];
                }
                y[i] = (float)acc;
            }
        }
}
