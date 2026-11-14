// CPU reference: logits[i][c] = dot(X[i], W[c]) in double, loss = mean over rows of logsumexp_c(logits[i]) - logits[i][labels[i]].
inline void reference(const float* X, const float* W, const int* labels, float* loss, int N, int D, int C) {
    double total = 0;
    std::vector<double> z(C);
    for (int i = 0; i < N; ++i) {
        const float* x = X + (size_t)i * D;
        double mx = -1e300;
        for (int c = 0; c < C; ++c) {
            const float* w = W + (size_t)c * D;
            double s = 0;
            for (int d = 0; d < D; ++d) s += (double)x[d] * (double)w[d];
            z[c] = s;
            mx = std::max(mx, s);
        }
        double sum = 0;
        for (int c = 0; c < C; ++c) sum += std::exp(z[c] - mx);
        total += mx + std::log(sum) - z[labels[i]];
    }
    loss[0] = (float)(total / N);
}
