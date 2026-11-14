#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int rows, int cols, float lo, float hi, bool bench = false) {
    auto in = pz::rand_floats((size_t)rows * cols, lo, hi, 22 + rows * 7 + cols);
    std::vector<float> expected((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
        const float* x = &in[(size_t)r * cols];
        double m = -1e300, s = 0;
        for (int j = 0; j < cols; ++j) m = std::max(m, (double)x[j]);
        for (int j = 0; j < cols; ++j) s += std::exp((double)x[j] - m);
        for (int j = 0; j < cols; ++j) expected[(size_t)r * cols + j] = (float)(std::exp((double)x[j] - m) / s);
    }

    pz::DBuf<float> d_in(in), d_out((size_t)rows * cols);
    pz::launch_info(rows, 256);
    pz::info("input range", "[" + std::to_string((int)lo) + ", " + std::to_string((int)hi) + "]");
    softmax_rows<<<rows, 256>>>(d_out.ptr(), d_in.ptr(), rows, cols);
    pz::sync();

    if (!bench) pz::show("in", in, rows, cols);
    pz::expect_close("out", d_out.host(), expected, rows, cols, 1e-6, 1e-4);
    pz::check_guards(d_out, "out");

    if (bench) {
        float* o = d_out.ptr();
        const float* i = d_in.ptr();
        pz::bench(std::to_string(rows) + "x" + std::to_string(cols), 2.0 * 4.0 * rows * cols, 0,
                  [&] { softmax_rows<<<rows, 256>>>(o, i, rows, cols); });
    }
}

int main(int argc, char** argv) {
    pz::add_test("1 row x 4 columns (fewer elements than threads)", 15, [] { run_case(1, 4, -2.f, 2.f); });
    pz::add_test("4 x 1000, values in [-100, 100] (exp() overflows without max-subtraction)", 25,
                 [] { run_case(4, 1000, -100.f, 100.f); });
    pz::add_test("7 x 257 (one element more than a thread each)", 20, [] { run_case(7, 257, -10.f, 10.f); });
    pz::add_test("3 x 300, every value in [-300, -200] (a row where the maximum is negative)", 20,
                 [] { run_case(3, 300, -300.f, -200.f); });
    pz::add_test("4096 x 4096 (64 MB in, 64 MB out; benchmark)", 20, [] { run_case(4096, 4096, -5.f, 5.f, true); }, true);
    return pz::run_all(argc, argv);
}
