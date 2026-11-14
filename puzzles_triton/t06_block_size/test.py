import numpy as np

import harness_triton as pz

PERF_N = (1 << 25) + 5


def run_case(n, perf=False):
    a = pz.rand_floats(n, -5.0, 5.0, 7)
    expected = a * np.float32(2.5) - np.float32(1.0)
    d_a, d_out = pz.Buf(a), pz.Buf(n=n)
    launch = lambda: pz.user().scale_shift(d_out.t, d_a.t, n)
    launch()
    pz.show("a", a)
    # x * 2.5 - 1.0 may be fused into one FMA, so the last bit can differ from numpy's two steps.
    pz.expect_close("out", d_out.array(), expected, atol=1e-6, rtol=1e-6)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    if perf:
        pz.bench(f"scale and shift, {n} floats", 8.0 * n, 2.0 * n, launch)


pz.warmup(lambda: run_case(5))
pz.add_test("n = 1", 10, lambda: run_case(1))
pz.add_test("n = 5", 10, lambda: run_case(5))
pz.add_test("n = 1024", 20, lambda: run_case(1024))
pz.add_test("n = 100003", 25, lambda: run_case(100003))
pz.add_test(f"n = {PERF_N} (also timed)", 35, lambda: run_case(PERF_N, True), heavy=True)
