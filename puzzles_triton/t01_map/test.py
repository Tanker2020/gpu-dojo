import harness_triton as pz

SIZES = [(64, 64, 30), (512, 128, 30), (4096, 256, 40)]    # (elements, BLOCK_SIZE, points)


def run_case(n, block):
    a = pz.arange(n)
    expected = a + 10.0
    d_a, d_out = pz.Buf(a), pz.Buf(n=n)
    grid = (n // block,)
    pz.user().add_ten_kernel[grid](d_out.t, d_a.t, BLOCK_SIZE=block)
    pz.show("a", a)
    pz.expect_close("out", d_out.array(), expected)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")


pz.warmup(lambda: run_case(64, 64))
for n, block, pts in SIZES:
    pz.add_test(f"n = {n}, BLOCK_SIZE = {block} ({n // block} program{'s' if n // block > 1 else ''})", pts, lambda n=n, b=block: run_case(n, b))

