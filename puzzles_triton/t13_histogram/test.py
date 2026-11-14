import numpy as np

import harness_triton as pz


def make_data(size, mode):
    """Uniform random bytes, or a skewed input where nine out of ten bytes are 77."""
    rng = np.random.default_rng(21 + size + mode)
    data = rng.integers(0, 256, size, dtype=np.uint8)
    if mode == 1:
        pick = rng.integers(0, 10, size)
        data = np.where(pick != 0, np.uint8(77), data).astype(np.uint8)
    return data


def run_case(size, mode, perf=False):
    data = make_data(size, mode)
    expected = np.bincount(data, minlength=256).astype(np.uint32)
    d_data = pz.Buf(data)
    d_bins = pz.Buf(np.zeros(256, dtype=np.uint32))
    launch = lambda: pz.user().histogram(d_bins.t, d_data.t, size)
    launch()
    if size <= 4096:
        pz.show("data", data.astype(np.float32), 1, size)
    # Counts are whole numbers, so any correct kernel gives exactly this answer.
    pz.expect_equal("bins", d_bins.array(), expected, 16, 16)
    pz.check_guards(d_bins, "bins")
    pz.check_input_unchanged(d_data, "data")
    if perf:
        kind = "uniform" if mode == 0 else "skewed"
        before = lambda: d_bins.t.zero_()
        pz.bench(f"histogram, {size} bytes, {kind}", 1.0 * size, 0.0, launch, before=before)


pz.warmup(lambda: run_case(64, 0))
pz.add_test("size = 100 (one program, mostly idle lanes)", 8, lambda: run_case(100, 0))
pz.add_test("size = 100000, uniform random bytes", 10, lambda: run_case(100000, 0))
pz.add_test("size = 100000, skewed (nine of ten bytes are 77)", 10, lambda: run_case(100000, 1))
pz.add_test("size = 300001 (not a multiple of the block)", 7, lambda: run_case(300001, 0))
pz.add_test("size = 1 << 26, uniform random (also timed)", 7, lambda: run_case(1 << 26, 0, True), heavy=True)
pz.add_test("size = 1 << 26, skewed (also timed)", 8, lambda: run_case(1 << 26, 1, True), heavy=True)
