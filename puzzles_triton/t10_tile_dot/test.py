import numpy as np

import harness_triton as pz


def run_case(M, N, K, perf=False):
    a = pz.rand_floats(M * K, -1.0, 1.0, 11 * M + 3 * K + 7).reshape(M, K)
    b = pz.rand_floats(K * N, -1.0, 1.0, 13 * N + 5 * K + 11).reshape(K, N)
    expected = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
    d_a, d_b, d_out = pz.Buf(a), pz.Buf(b), pz.Buf(n=M * N)
    launch = lambda: pz.user().tile_dot(d_out.t, d_a.t, d_b.t, M, N, K)
    launch()
    pz.show("a", a, M, K)
    pz.show("b", b, K, N)
    # The reference's largest error on these tests was 2.9e-6; the tolerance is 4 times that.
    # A TF32 answer (about 7.5e-3 off) and a 1.0001-scaled answer fail.
    pz.expect_close("out", d_out.array().reshape(M, N), expected, M, N, atol=1.2e-5, rtol=0.0)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    pz.check_input_unchanged(d_b, "b")
    if perf:
        pz.bench(f"tile dot, {M} x {N} x {K}", 4.0 * (M * K + K * N + M * N), 2.0 * M * N * K, launch)


pz.warmup(lambda: run_case(16, 16, 16))
pz.add_test("16 x 16 x 16 (the smallest tile)", 20, lambda: run_case(16, 16, 16))
pz.add_test("32 x 16 x 64 (a tall, thin tile)", 20, lambda: run_case(32, 16, 64))
pz.add_test("64 x 32 x 16 (K is the short side)", 25, lambda: run_case(64, 32, 16))
pz.add_test("20 x 24 x 17 (every side is ragged)", 15, lambda: run_case(20, 24, 17))
pz.add_test("1 x 32 x 16 (one row)", 10, lambda: run_case(1, 32, 16))
pz.add_test("32 x 1 x 16 (one column)", 10, lambda: run_case(32, 1, 16))
pz.add_test("64 x 64 x 64 (also timed)", 35, lambda: run_case(64, 64, 64, True), heavy=True)
