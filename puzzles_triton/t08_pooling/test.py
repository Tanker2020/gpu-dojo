import numpy as np

import harness_triton as pz


def run_case(n, perf=False):
    a = pz.rand_ints(n, -9, 9, 1234 + n)
    expected = a.copy()
    expected[1:] += a[:-1]          # a[i-1], zero at i = 0
    expected[2:] += a[:-2]          # a[i-2], zero at i = 0 and i = 1
    d_a, d_out = pz.Buf(a), pz.Buf(n=n)
    launch = lambda: pz.user().pool3(d_out.t, d_a.t, n)
    launch()
    pz.show("a", a)
    pz.expect_equal("out", d_out.array(), expected)   # whole numbers: exact in any order
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    if perf:
        pz.bench(f"sliding-window sums, {n} floats", 8.0 * n, 2.0 * n, launch)


pz.warmup(lambda: run_case(8))
pz.add_test("n = 1", 8, lambda: run_case(1))
pz.add_test("n = 2", 8, lambda: run_case(2))
pz.add_test("n = 3", 8, lambda: run_case(3))
pz.add_test("n = 8", 10, lambda: run_case(8))
pz.add_test("n = 20", 10, lambda: run_case(20))
pz.add_test("n = 1024", 10, lambda: run_case(1024))
pz.add_test("n = 2048", 10, lambda: run_case(2048))
pz.add_test("n = 10000", 16, lambda: run_case(10000))
pz.add_test("n = 33554437 (also timed)", 20, lambda: run_case(33554437, True), heavy=True)
