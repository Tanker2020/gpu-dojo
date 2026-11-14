#include "harness.cuh"
#define TPB 256
#include "user_kernel.cu"

static void run_case(int rows, int cols) {
    size_t n = (size_t)rows * cols;
    auto a = pz::rand_ints(n, 0, 9, 4 + rows * 7 + cols);
    std::vector<float> expected(rows);
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int c = 0; c < cols; ++c) s += a[(size_t)r * cols + c];
        expected[r] = (float)s;
    }

    pz::DBuf<float> d_a(a), d_out(rows);
    pz::launch_info(rows, TPB);
    row_sum<<<rows, TPB>>>(d_out.ptr(), d_a.ptr(), rows, cols);
    pz::sync();

    pz::show("a", a, rows, cols);
    pz::expect_equal("out", d_out.host(), expected, rows, 1);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("4 x 6 (rows shorter than the block)", 25, [] { run_case(4, 6); });
    pz::add_test("3 x 1000 (each thread handles several columns)", 30, [] { run_case(3, 1000); });
    pz::add_test("10 x 300 (not a multiple of TPB)", 20, [] { run_case(10, 300); });
    pz::add_test("512 x 4096", 25, [] { run_case(512, 4096); }, true);
    return pz::run_all(argc, argv);
}
