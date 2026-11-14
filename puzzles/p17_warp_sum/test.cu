#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int size) {
    auto a = pz::rand_ints(size, 0, 9, 17 + size);
    int nw = (size + 31) / 32;
    std::vector<float> expected(nw, 0.f);
    for (int w = 0; w < nw; ++w) {
        double s = 0;
        for (int j = w * 32; j < std::min(size, w * 32 + 32); ++j) s += a[j];
        expected[w] = (float)s;
    }
    int blocks = pz::ceil_div(size, 256);
    pz::DBuf<float> d_a(a), d_out(nw);
    pz::launch_info(blocks, 256);
    pz::info("output length", std::to_string(nw));
    warp_sum<<<blocks, 256>>>(d_out.ptr(), d_a.ptr(), size);
    pz::sync();

    pz::show("a", a, std::max(1, (size + 31) / 32), 32);
    pz::expect_equal("out", d_out.host(), expected, nw, 1);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 32 (one full warp)", 20, [] { run_case(32); });
    pz::add_test("size = 100 (last warp has only 4 elements, block mostly empty)", 30, [] { run_case(100); });
    pz::add_test("size = 1000 (4 blocks, last one partial)", 30, [] { run_case(1000); });
    pz::add_test("size = 1 << 20", 20, [] { run_case(1 << 20); }, true);
    return pz::run_all(argc, argv);
}
