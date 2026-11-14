import numpy as np

import harness_triton as pz


def run_case(M, N, K, perf=False, strided_in=False, strided_out=False):
    a = pz.rand_floats(M * K, -1.0, 1.0, 1000 + 3 * M + K).reshape(M, K)
    b = pz.rand_floats(K * N, -1.0, 1.0, 2000 + 5 * N + K).reshape(K, N)
    expected = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
    if strided_in:
        # The transposed views: element (i, j) of A sits at j * M + i, so the row stride is 1
        # and the column stride is M. A kernel that uses rm * K and kk * N reads the wrong data.
        d_a = pz.Buf(np.ascontiguousarray(a.T))
        d_b = pz.Buf(np.ascontiguousarray(b.T))
        view_a, view_b = d_a.t.view(K, M).t(), d_b.t.view(N, K).t()
    else:
        d_a, d_b = pz.Buf(a), pz.Buf(b)
        view_a, view_b = d_a.t.view(M, K), d_b.t.view(K, N)
    if strided_out:
        # A column slice of a wider buffer: the row stride is W, not N.
        W = N + 7
        d_out = pz.Buf(n=M * W)
        view_out = d_out.t.view(M, W)[:, :N]
        result = lambda: d_out.array().reshape(M, W)[:, :N]
    else:
        d_out = pz.Buf(n=M * N)
        view_out = d_out.t.view(M, N)
        result = lambda: d_out.array().reshape(M, N)
    launch = lambda: pz.user().matmul_tiled(view_out, view_a, view_b, M, N, K)
    launch()
    if not perf:
        pz.show("a", a, M, K)
        pz.show("b", b, K, N)
    # The reference's largest error over these tests was 8.0e-5; the tolerance is 4 times that.
    # A TF32 answer (about 3.9e-2 off), a 1.0001-scaled answer and one missing the last
    # K step all fail.
    pz.expect_close("C", result(), expected, M, N, atol=3.3e-4, rtol=0.0)
    pz.check_guards(d_out, "C")
    pz.check_input_unchanged(d_a, "a")
    pz.check_input_unchanged(d_b, "b")
    if perf:
        pz.bench(f"matmul, {M} x {N} x {K}", 4.0 * (M * K + K * N + M * N), 2.0 * M * N * K, launch)


pz.warmup(lambda: run_case(16, 16, 16))
pz.add_test("M=1, N=1, K=1", 8, lambda: run_case(1, 1, 1))
pz.add_test("M=3, N=5, K=7", 8, lambda: run_case(3, 5, 7))
pz.add_test("M=1, N=129, K=65 (one row)", 12, lambda: run_case(1, 129, 65))
pz.add_test("M=129, N=1, K=65 (one column)", 12, lambda: run_case(129, 1, 65))
pz.add_test("M=100, N=70, K=50", 15, lambda: run_case(100, 70, 50))
pz.add_test("M=64, N=64, K=33 (K ends part-way through its blocks)", 15, lambda: run_case(64, 64, 33))
pz.add_test("M=300, N=500, K=65 (several tiles each way)", 15, lambda: run_case(300, 500, 65))
pz.add_test("M=48, N=40, K=24 (a and b are transposed views)", 6, lambda: run_case(48, 40, 24, strided_in=True))
pz.add_test("M=40, N=30, K=24 (out is a column slice of a wider buffer)", 6, lambda: run_case(40, 30, 24, strided_out=True))
pz.add_test("M=1024, N=1024, K=1024 (also timed)", 15, lambda: run_case(1024, 1024, 1024, True), heavy=True)
