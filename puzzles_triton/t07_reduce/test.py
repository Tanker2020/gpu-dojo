import numpy as np

import harness_triton as pz


def run_case(n_rows, n_cols, perf=False):
    a = pz.rand_ints(n_rows * n_cols, 0, 9, 4 + n_rows * 7 + n_cols).reshape(n_rows, n_cols)
    expected = a.astype(np.float64).sum(axis=1).astype(np.float32)   # whole numbers: exact in any order
    d_a, d_out = pz.Buf(a), pz.Buf(n=n_rows)
    launch = lambda: pz.user().row_sum(d_out.t, d_a.t, n_rows, n_cols)
    launch()
    pz.show("a", a, n_rows, n_cols)
    pz.expect_equal("out", d_out.array(), expected)   # out is 1D: messages say out[0], not out[0][0]
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    if perf:
        pz.bench(f"row sums, {n_rows} x {n_cols}", 4.0 * (n_rows * n_cols + n_rows), 1.0 * n_rows * n_cols, launch)


pz.warmup(lambda: run_case(4, 6))
pz.add_test("1 x 6", 10, lambda: run_case(1, 6))
pz.add_test("6 x 1", 10, lambda: run_case(6, 1))
pz.add_test("4 x 6", 10, lambda: run_case(4, 6))
pz.add_test("3 x 1000", 15, lambda: run_case(3, 1000))
pz.add_test("10 x 300", 15, lambda: run_case(10, 300))
pz.add_test("2 x 5000 (n_cols > 4096)", 20, lambda: run_case(2, 5000))
pz.add_test("4097 x 4093 (also timed)", 20, lambda: run_case(4097, 4093, True), heavy=True)
