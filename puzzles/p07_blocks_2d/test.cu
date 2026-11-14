#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int rows, int cols, int bx, int by) {
    size_t n = (size_t)rows * cols;
    auto a = pz::arange(n);
    std::vector<float> expected(n);
    for (size_t i = 0; i < n; ++i) expected[i] = a[i] + 10.0f;

    pz::DBuf<float> d_a(a), d_out(n);
    dim3 block(bx, by), grid(pz::ceil_div(cols, bx), pz::ceil_div(rows, by));
    pz::launch_info(grid, block);
    add_ten_2d_blocks<<<grid, block>>>(d_out.ptr(), d_a.ptr(), rows, cols);
    pz::sync();

    pz::show("a", a, rows, cols);
    pz::expect_close("out", d_out.host(), expected, rows, cols);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("5 x 7 matrix, 3x3 blocks (3x2 grid, edges overhang)", 30, [] { run_case(5, 7, 3, 3); });
    pz::add_test("64 x 48 matrix, 16x16 blocks", 30, [] { run_case(64, 48, 16, 16); });
    pz::add_test("1000 x 777 matrix, 16x16 blocks", 40, [] { run_case(1000, 777, 16, 16); });
    return pz::run_all(argc, argv);
}
