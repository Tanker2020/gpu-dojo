import numpy as np

import harness_triton as pz

# The reference's largest error over these tests was 2.980e-8, stored in data.json; the tolerance is 4 times that.
REF_MAX = 2.980e-8
ATOL = 4.0 * REF_MAX


def run_case(rows, cols, lo, hi, seed, perf=False):
    x = pz.rand_floats(rows * cols, lo, hi, seed).reshape(rows, cols)
    xd = x.astype(np.float64)
    m = xd.max(axis=1, keepdims=True)
    e = np.exp(xd - m)
    expected = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    d_x, d_out = pz.Buf(x), pz.Buf(n=rows * cols)
    launch = lambda: pz.user().softmax_rows(d_out.t.view(rows, cols), d_x.t.view(rows, cols), rows, cols)
    launch()
    if not perf:
        pz.show("in", x, rows, cols)
    pz.expect_close("out", d_out.array().reshape(rows, cols), expected, rows, cols, atol=ATOL, rtol=0.0)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_x, "in")
    if perf:
        pz.bench(f"softmax, {rows} x {cols}", 8.0 * rows * cols, 0.0, launch)


pz.warmup(lambda: run_case(2, 8, -1.0, 1.0, 5))
pz.add_test("1 x 4 (fewer elements than a usual block)", 7, lambda: run_case(1, 4, -2.0, 2.0, 22))
pz.add_test("7 x 257 (not a multiple of a block)", 7, lambda: run_case(7, 257, -10.0, 10.0, 31))
pz.add_test("4 x 1000, scores in [-100, 100] (exp overflows without the max)", 9, lambda: run_case(4, 1000, -100.0, 100.0, 44))
pz.add_test("3 x 300, every score in [-300, -200] (a negative maximum)", 7, lambda: run_case(3, 300, -300.0, -200.0, 55))
pz.add_test("2 x 5000 (a row longer than a small block)", 7, lambda: run_case(2, 5000, -5.0, 5.0, 66))
pz.add_test("2 x 300, scores in [900, 1000] (large scores)", 7, lambda: run_case(2, 300, 900.0, 1000.0, 77))
pz.add_test("2048 x 4096 (also timed)", 6, lambda: run_case(2048, 4096, -5.0, 5.0, 88, True), heavy=True)
