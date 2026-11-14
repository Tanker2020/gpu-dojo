#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int size, int tpb) {
    auto a = pz::arange(size);
    std::vector<float> expected(size);
    for (int i = 0; i < size; ++i) expected[i] = a[i] + 10.0f;

    pz::DBuf<float> d_a(a), d_out(size);
    dim3 grid(pz::ceil_div(size, tpb)), block(tpb);
    pz::launch_info(grid, block);
    add_ten_blocks<<<grid, block>>>(d_out.ptr(), d_a.ptr(), size);
    pz::sync();

    pz::show("a", a);
    pz::expect_close("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 9, 4 threads per block (3 blocks, last one mostly empty)", 30, [] { run_case(9, 4); });
    pz::add_test("size = 1000, 128 threads per block", 30, [] { run_case(1000, 128); });
    pz::add_test("size = 1<<20, 256 threads per block", 40, [] { run_case(1 << 20, 256); });
    return pz::run_all(argc, argv);
}
