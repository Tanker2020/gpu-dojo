#include "harness.cuh"
#define TILE 32
#define BLOCK_ROWS 8
#include "user_kernel.cu"

static void run_case(int rows, int cols, bool bench = false) {
    auto in = pz::arange<float>((size_t)rows * cols, 1);   // every element distinct: any misplacement shows
    std::vector<float> expected((size_t)rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) expected[(size_t)c * rows + r] = in[(size_t)r * cols + c];

    pz::DBuf<float> d_in(in), d_out((size_t)rows * cols);
    dim3 block(TILE, BLOCK_ROWS), grid(pz::ceil_div(cols, TILE), pz::ceil_div(rows, TILE));
    pz::launch_info(grid, block);
    pz::info("shape", "in " + std::to_string(rows) + "x" + std::to_string(cols) + " -> out " + std::to_string(cols) +
                          "x" + std::to_string(rows));
    transpose<<<grid, block>>>(d_out.ptr(), d_in.ptr(), rows, cols);
    pz::sync();

    if (!bench) pz::show("in", in, rows, cols);
    pz::expect_equal("out", d_out.host(), expected, cols, rows);
    pz::check_guards(d_out, "out");

    if (bench) {
        float* o = d_out.ptr();
        const float* i = d_in.ptr();
        pz::bench(std::to_string(rows) + "x" + std::to_string(cols), 2.0 * 4.0 * rows * cols, 0,
                  [&] { transpose<<<grid, block>>>(o, i, rows, cols); });
    }
}

int main(int argc, char** argv) {
    pz::add_test("5 x 7 (smaller than one tile)", 20, [] { run_case(5, 7); });
    pz::add_test("33 x 65 (partial tiles in both directions)", 30, [] { run_case(33, 65); });
    // Non-heavy: this one runs under racecheck too, so keep it small (a racy kernel on 800 tiles produces hundreds of
    // millions of hazards and racecheck would run for minutes). 6 x 5 tiles still cover non-square and block-swap bugs.
    pz::add_test("170 x 130 (non-square, not a multiple of 32)", 15, [] { run_case(170, 130); });
    pz::add_test("1000 x 777 (large, non-square)", 15, [] { run_case(1000, 777); }, true);
    pz::add_test("4096 x 4096 (benchmark)", 20, [] { run_case(4096, 4096, true); }, true);
    return pz::run_all(argc, argv);
}
