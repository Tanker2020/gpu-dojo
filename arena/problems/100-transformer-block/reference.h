// CPU reference (double): one pre-norm decoder block.
//   h1 = LayerNorm(x; ln1_g, ln1_b)                 (per row: mean, biased variance, rstd = 1/sqrt(var + 1e-5))
//   q, k, v = h1 Wq, h1 Wk, h1 Wv                    (S x D; weights are D x D, row-major (in, out): q[i][o] = sum_c h1[i][c] Wq[c*D + o])
//   head hd uses the columns [hd*dh, (hd+1)*dh) of q, k, v (dh = D / H); causal attention per head: softmax_j<=i(q_i . k_j / sqrt(dh)) weights on v_j
//   x2 = x + concat_heads(attn) Wo
//   h2 = LayerNorm(x2; ln2_g, ln2_b)
//   out = x2 + gelu(h2 W1) W2                        (W1: D x F, W2: F x D; gelu = tanh approximation 0.5 u (1 + tanh(sqrt(2/pi) (u + 0.044715 u^3))))
inline void reference(const float* x, const float* ln1_g, const float* ln1_b, const float* Wq, const float* Wk, const float* Wv, const float* Wo,
                      const float* ln2_g, const float* ln2_b, const float* W1, const float* W2, float* out, int S, int D, int H, int F) {
    const double eps = 1e-5;
    const int dh = D / H;
    auto layernorm = [&](const std::vector<double>& in, const float* g, const float* b, std::vector<double>& o) {
        o.assign((size_t)S * D, 0.0);
        for (int i = 0; i < S; ++i) {
            double mu = 0, var = 0;
            for (int c = 0; c < D; ++c) mu += in[(size_t)i * D + c];
            mu /= D;
            for (int c = 0; c < D; ++c) var += (in[(size_t)i * D + c] - mu) * (in[(size_t)i * D + c] - mu);
            var /= D;
            const double rs = 1.0 / std::sqrt(var + eps);
            for (int c = 0; c < D; ++c) o[(size_t)i * D + c] = (in[(size_t)i * D + c] - mu) * rs * (double)g[c] + (double)b[c];
        }
    };
    auto matmul = [&](const std::vector<double>& A, const float* B, int n, int k, int m, std::vector<double>& C) {
        C.assign((size_t)n * m, 0.0);
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < k; ++c) {
                const double a = A[(size_t)i * k + c];
                for (int o = 0; o < m; ++o) C[(size_t)i * m + o] += a * (double)B[(size_t)c * m + o];
            }
    };
    std::vector<double> X((size_t)S * D), h1, q, k, v, a((size_t)S * D, 0.0), ao, x2((size_t)S * D), h2, m1, m2;
    for (size_t i = 0; i < X.size(); ++i) X[i] = x[i];
    layernorm(X, ln1_g, ln1_b, h1);
    matmul(h1, Wq, S, D, D, q); matmul(h1, Wk, S, D, D, k); matmul(h1, Wv, S, D, D, v);
    std::vector<double> sc(S);
    const double scale = 1.0 / std::sqrt((double)dh);
    for (int hd = 0; hd < H; ++hd)
        for (int i = 0; i < S; ++i) {
            double mx = -1e300;
            for (int j = 0; j <= i; ++j) {
                double d = 0;
                for (int c = 0; c < dh; ++c) d += q[(size_t)i * D + hd * dh + c] * k[(size_t)j * D + hd * dh + c];
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double z = 0;
            for (int j = 0; j <= i; ++j) { sc[j] = std::exp(sc[j] - mx); z += sc[j]; }
            for (int j = 0; j <= i; ++j)
                for (int c = 0; c < dh; ++c) a[(size_t)i * D + hd * dh + c] += sc[j] / z * v[(size_t)j * D + hd * dh + c];
        }
    matmul(a, Wo, S, D, D, ao);
    for (size_t i = 0; i < x2.size(); ++i) x2[i] = X[i] + ao[i];
    layernorm(x2, ln2_g, ln2_b, h2);
    matmul(h2, W1, S, D, F, m1);
    for (auto& u : m1) u = 0.5 * u * (1.0 + std::tanh(0.7978845608028654 * (u + 0.044715 * u * u * u)));
    matmul(m1, W2, S, F, D, m2);
    for (size_t i = 0; i < x2.size(); ++i) out[i] = (float)(x2[i] + m2[i]);
}

// Custom generator for all eleven input arrays.  Weights are N(0, gain / sqrt(fan_in)), LayerNorm scales 1 + 0.25 N(0,1), shifts 0.25 N(0,1).
//   block_std     x ~ N(0.5, 1.5), gain 1.5 for Wq, Wk, Wv, W1 and 1 for Wo, W2
//   block_bigmean x ~ N(90, 0.5): a LayerNorm computed as E[x^2] - mean^2 loses most digits; gain as above
//   block_lowvar  x ~ N(0.5, 0.02): the variance (4e-4) is comparable to eps (1e-5), so a wrong epsilon shows
//   block_sharp   gain 8 for Wq, Wk: attention scores of standard deviation ~60 (up to ~200), needs the softmax maximum
inline void block_fill(Case& c, std::mt19937& rng, double xmean, double xstd, double qk_gain) {
    std::normal_distribution<double> nd(0.0, 1.0);
    const int S = c.S, D = c.D, F = c.F;
    auto fill = [&](std::vector<float>& v, size_t n, double mean, double sd) { v.resize(n); for (auto& e : v) e = (float)(mean + sd * nd(rng)); };
    fill(c.x, (size_t)S * D, xmean, xstd);
    fill(c.ln1_g, D, 1.0, 0.25); fill(c.ln1_b, D, 0.0, 0.25); fill(c.ln2_g, D, 1.0, 0.25); fill(c.ln2_b, D, 0.0, 0.25);
    const double sd = 1.0 / std::sqrt((double)D);
    fill(c.Wq, (size_t)D * D, 0.0, qk_gain * sd); fill(c.Wk, (size_t)D * D, 0.0, qk_gain * sd); fill(c.Wv, (size_t)D * D, 0.0, 1.5 * sd);
    fill(c.Wo, (size_t)D * D, 0.0, sd);
    fill(c.W1, (size_t)D * F, 0.0, 1.5 * sd);
    fill(c.W2, (size_t)F * D, 0.0, 1.0 / std::sqrt((double)F));
}
inline void gen_block_std(Case& c, std::mt19937& rng)     { block_fill(c, rng, 0.5, 1.5, 1.5); }
inline void gen_block_bigmean(Case& c, std::mt19937& rng) { block_fill(c, rng, 90.0, 0.5, 1.5); }
inline void gen_block_lowvar(Case& c, std::mt19937& rng)  { block_fill(c, rng, 0.5, 0.02, 1.5); }
inline void gen_block_sharp(Case& c, std::mt19937& rng)   { block_fill(c, rng, 0.5, 1.5, 8.0); }
