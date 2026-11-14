#include "harness.cuh"
#define TPB 256
#include "user_kernel.cu"

static void run_case(int size) {
    auto a = pz::rand_ints(size, 0, 9, 99 + size);
    std::vector<float> expected(size);
    double s = 0;
    for (int i = 0; i < size; ++i) { s += a[i]; expected[i] = (float)s; }

    int nb = (int)pz::ceil_div(size, TPB);
    pz::DBuf<float> d_a(a), d_out(size), d_sums(nb), d_sums_scan(nb);
    pz::launch_info(nb, TPB);
    pz::info("blocks", std::to_string(nb));

    scan_blocks<<<nb, TPB>>>(d_out.ptr(), d_a.ptr(), d_sums.ptr(), size);
    pz::sync("scan_blocks (pass 1)");
    if (nb > 1) {
        scan_blocks<<<1, TPB>>>(d_sums_scan.ptr(), d_sums.ptr(), nullptr, nb);
        pz::sync("scan_blocks (scan of the block totals)");
        add_offsets<<<nb, TPB>>>(d_out.ptr(), d_sums_scan.ptr(), size);
        pz::sync("add_offsets");
    }

    pz::show("a", a);
    pz::expect_equal("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 256 (one block, no second pass)", 20, [] { run_case(256); });
    pz::add_test("size = 1000 (4 blocks, last one partial)", 30, [] { run_case(1000); });
    pz::add_test("size = 3000 (12 blocks)", 20, [] { run_case(3000); });
    pz::add_test("size = 65536 (256 blocks)", 30, [] { run_case(65536); }, true);
    return pz::run_all(argc, argv);
}
