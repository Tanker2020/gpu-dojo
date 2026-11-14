import numpy as np

import harness_triton as pz

# The reference's largest error over these tests was 1.788e-7, stored in data.json; the tolerance is 4 times that.
REF_MAX = 1.788e-7
ATOL = 4.0 * REF_MAX


def expected_attention(q, k, v):
    qd, kd, vd = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    scores = (qd @ kd.T) / (q.shape[1] ** 0.5)
    scores -= scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    return (p @ vd).astype(np.float32)


def check_case(q, k, v, seed, perf=False):
    n, d = q.shape
    expected = expected_attention(q, k, v)
    d_q, d_k, d_v, d_out = pz.Buf(q), pz.Buf(k), pz.Buf(v), pz.Buf(n=n * d)
    launch = lambda: pz.user().attention(d_out.t.view(n, d), d_q.t.view(n, d), d_k.t.view(n, d),
                                         d_v.t.view(n, d), n, d)
    launch()
    if not perf and n <= 64:
        pz.show("q", q, n, d)
    pz.expect_close("out", d_out.array().reshape(n, d), expected, n, d, atol=ATOL, rtol=0.0)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_q, "q")
    pz.check_input_unchanged(d_k, "k")
    pz.check_input_unchanged(d_v, "v")
    if perf:
        pz.bench(f"attention, n={n}, d={d}", 4.0 * 4.0 * n * d, 4.0 * n * n * d, launch)


def run_case(n, d, lo, hi, seed, perf=False):
    q = pz.rand_floats(n * d, lo, hi, seed).reshape(n, d)
    k = pz.rand_floats(n * d, lo, hi, seed + 1).reshape(n, d)
    v = pz.rand_floats(n * d, -1.0, 1.0, seed + 2).reshape(n, d)
    check_case(q, k, v, seed, perf)


def run_stale_max_case():
    """The first key block scores 0 and every later key scores 400: a maximum from the first block cannot hold exp."""
    n, d = 128, 16
    q = np.ones((n, d), dtype=np.float32)
    k = np.zeros((n, d), dtype=np.float32)
    k[n // 2:] = 100.0
    v = pz.rand_floats(n * d, -1.0, 1.0, 167).reshape(n, d)
    check_case(q, k, v, 167)


pz.warmup(lambda: run_case(2, 16, -1.0, 1.0, 3))
pz.add_test("n=1, d=16 (one query and one key)", 5, lambda: run_case(1, 16, -1.0, 1.0, 161))
pz.add_test("n=17, d=16 (not a multiple of the blocks)", 6, lambda: run_case(17, 16, -1.0, 1.0, 162))
pz.add_test("n=100, d=32 (several key blocks)", 7, lambda: run_case(100, 32, -1.0, 1.0, 163))
pz.add_test("n=300, d=64 (the last key block is partial)", 7, lambda: run_case(300, 64, -1.0, 1.0, 164))
pz.add_test("n=64, d=16, values in [5, 10] (every score above 100)", 8, lambda: run_case(64, 16, 5.0, 10.0, 165))
pz.add_test("n=128, d=16, first 64 keys score 0, last 64 score 400 (a stale maximum overflows)", 8, run_stale_max_case)
pz.add_test("n=1024, d=64 (also timed)", 9, lambda: run_case(1024, 64, -1.0, 1.0, 166, True), heavy=True)
