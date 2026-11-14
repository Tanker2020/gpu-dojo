import numpy as np

import harness_triton as pz


def run_case(n_rows, n_cols, perf=False):
    n = n_rows * n_cols
    a = pz.rand_ints(n, 0, 9, 400 + n_rows * 7 + n_cols).reshape(n_rows, n_cols)
    expected = a + np.float32(10.0)          # whole numbers: exact in float32
    d_a, d_out = pz.Buf(a), pz.Buf(n=n)
    launch = lambda: pz.user().add_ten_2d(d_out.t, d_a.t, n_rows, n_cols)
    launch()
    pz.show("a", a, n_rows, n_cols)
    pz.expect_equal("out", d_out.array(), expected, n_rows, n_cols)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    if perf:
        pz.bench(f"2D add ten, {n_rows} x {n_cols}", 8.0 * n, 1.0 * n, launch)


pz.warmup(lambda: run_case(1, 6))
pz.add_test("1 x 1000 (one row)", 10, lambda: run_case(1, 1000))
pz.add_test("1000 x 1 (one column)", 10, lambda: run_case(1000, 1))
pz.add_test("37 x 53", 20, lambda: run_case(37, 53))
pz.add_test("129 x 257", 20, lambda: run_case(129, 257))
pz.add_test("1024 x 1024", 20, lambda: run_case(1024, 1024))
pz.add_test("4097 x 8191 (also timed)", 20, lambda: run_case(4097, 8191, True), heavy=True)
