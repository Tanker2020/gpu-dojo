import numpy as np

import harness_triton as pz

EPS = 1e-5
# The reference's largest error over these tests was 4.768e-7, stored in data.json; the tolerance is 4 times that.
REF_MAX = 4.768e-7
ATOL = 4.0 * REF_MAX


def run_case(rows, cols, seed, constant=None, lo=-1.0, hi=1.0, perf=False):
    if constant is None:
        x = pz.rand_floats(rows * cols, lo, hi, seed).reshape(rows, cols)
    else:
        x = np.full((rows, cols), constant, dtype=np.float32)
    w = pz.rand_floats(cols, -1.0, 1.0, seed + 1)
    b = pz.rand_floats(cols, -1.0, 1.0, seed + 2)
    xd = x.astype(np.float64)
    mean = xd.mean(axis=1, keepdims=True)
    var = ((xd - mean) ** 2).mean(axis=1, keepdims=True)     # biased: divide by n_cols
    expected = ((xd - mean) / np.sqrt(var + EPS) * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)
    d_x, d_w, d_b, d_out = pz.Buf(x), pz.Buf(w), pz.Buf(b), pz.Buf(n=rows * cols)
    launch = lambda: pz.user().layer_norm(d_out.t.view(rows, cols), d_x.t.view(rows, cols), d_w.t, d_b.t, rows, cols)
    launch()
    if not perf and rows * cols <= 4096:
        pz.show("x", x, rows, cols)
    pz.expect_close("out", d_out.array().reshape(rows, cols), expected, rows, cols, atol=ATOL, rtol=0.0)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_x, "x")
    pz.check_input_unchanged(d_w, "w")
    pz.check_input_unchanged(d_b, "b")
    if perf:
        pz.bench(f"layer norm, {rows} x {cols}", 4.0 * (4.0 * rows * cols + 2.0 * cols), 0.0, launch)


pz.warmup(lambda: run_case(2, 8, 7))
pz.add_test("4 x 1 (one column: variance 0)", 6, lambda: run_case(4, 1, 101))
pz.add_test("3 x 3 (odd and small)", 5, lambda: run_case(3, 3, 102))
pz.add_test("5 x 7 (not a multiple of a block)", 6, lambda: run_case(5, 7, 103))
pz.add_test("4 x 300 (a row that spans several small blocks)", 6, lambda: run_case(4, 300, 104))
pz.add_test("2 x 1000 (not a power of two)", 5, lambda: run_case(2, 1000, 105))
pz.add_test("2 x 5000 (a row longer than a small block)", 5, lambda: run_case(2, 5000, 106))
pz.add_test("3 x 512, every value 2.5 (variance 0)", 5, lambda: run_case(3, 512, 107, constant=2.5))
pz.add_test("3 x 1000, every value in [-2.5, 2.5] (variance about 2)", 6, lambda: run_case(3, 1000, 109, lo=-2.5, hi=2.5))
pz.add_test("2048 x 4096 (also timed)", 6, lambda: run_case(2048, 4096, 108, perf=True), heavy=True)
