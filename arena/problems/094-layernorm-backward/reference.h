// CPU reference (double): LayerNorm forward is y = gamma * (x - mean) * rstd + beta with mean = E[x], var = E[(x - mean)^2] (biased), rstd = 1 / sqrt(var + eps).
// Backward, for a row with xhat = (x - mean) * rstd and g = dy * gamma:
//   dx = rstd * (g - mean(g) - xhat * mean(g * xhat))      dgamma = sum over rows of dy * xhat      dbeta = sum over rows of dy
// (checked against central finite differences of the forward pass during development).
inline void reference(const float* dy, const float* x, const float* gamma, float* dx, float* dgamma, float* dbeta, int N, int D, float eps) {
    std::vector<double> dg(D, 0.0), db(D, 0.0), xh(D), g(D);
    for (int i = 0; i < N; ++i) {
        const float* xr = x + (size_t)i * D;
        const float* dr = dy + (size_t)i * D;
        double mean = 0;
        for (int j = 0; j < D; ++j) mean += xr[j];
        mean /= D;
        double var = 0;
        for (int j = 0; j < D; ++j) var += ((double)xr[j] - mean) * ((double)xr[j] - mean);
        var /= D;
        double rstd = 1.0 / std::sqrt(var + (double)eps);
        double a = 0, b = 0;
        for (int j = 0; j < D; ++j) {
            xh[j] = ((double)xr[j] - mean) * rstd;
            g[j] = (double)dr[j] * (double)gamma[j];
            a += g[j];
            b += g[j] * xh[j];
        }
        a /= D; b /= D;
        for (int j = 0; j < D; ++j) {
            dx[(size_t)i * D + j] = (float)(rstd * (g[j] - a - xh[j] * b));
            dg[j] += (double)dr[j] * xh[j];
            db[j] += (double)dr[j];
        }
    }
    for (int j = 0; j < D; ++j) { dgamma[j] = (float)dg[j]; dbeta[j] = (float)db[j]; }
}

// Custom generator for x: even rows are constant (variance exactly 0, a different value per row), odd rows are N(0, 1).
inline void gen_x_mixed(Case& c, std::mt19937& rng) {
    c.x.resize((size_t)c.N * c.D);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < c.N; ++i)
        for (int j = 0; j < c.D; ++j) c.x[(size_t)i * c.D + j] = (i % 2 == 0) ? 0.1f * (float)(i % 7) - 0.2f : nd(rng);
}
