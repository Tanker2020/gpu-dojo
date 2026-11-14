import numpy as np

import harness_triton as pz


def run_case(n_rows, n_cols, perf=False):
    n = n_rows * n_cols
    a = pz.rand_ints(n_cols, 0, 9, 500 + n_rows * 7 + n_cols)   # row vector: one value per column
    b = pz.rand_ints(n_rows, 0, 9, 900 + n_rows * 7 + n_cols)   # column vector: one value per row
    expected = a[None, :] + b[:, None]                          # whole numbers: exact in float32
    d_a, d_b, d_out = pz.Buf(a), pz.Buf(b), pz.Buf(n=n)
    launch = lambda: pz.user().broadcast_add(d_out.t, d_a.t, d_b.t, n_rows, n_cols)
    launch()
    pz.show("a", a)
    pz.show("b", b)
    pz.expect_equal("out", d_out.array(), expected, n_rows, n_cols)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    pz.check_input_unchanged(d_b, "b")
    if perf:
        pz.bench(f"broadcast add, {n_rows} x {n_cols}", 4.0 * (n + n_rows + n_cols), 1.0 * n, launch)


pz.warmup(lambda: run_case(5, 7))
pz.add_test("1 x 1000 (one row)", 10, lambda: run_case(1, 1000))
pz.add_test("1000 x 1 (one column)", 10, lambda: run_case(1000, 1))
pz.add_test("5 x 7", 20, lambda: run_case(5, 7))
pz.add_test("129 x 257", 20, lambda: run_case(129, 257))
pz.add_test("1024 x 1024", 20, lambda: run_case(1024, 1024))
pz.add_test("4097 x 8191 (also timed)", 20, lambda: run_case(4097, 8191, True), heavy=True)
