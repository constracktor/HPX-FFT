#include "../../core/include/hpxfft/2D/shared/naive.hpp"
#include "../../core/include/hpxfft/util/print_vector_2d.hpp"
#include "../common/check_shared.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <hpx/hpx_init.hpp>
#include <stdexcept>

using hpxfft::fft2D::shared::naive;
using real = double;

int entrypoint_test1(int argc, char *argv[])
{
    // Parameters and Data structures
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    // choose dimensions consistent with the implementation:
    const std::size_t n_row = 4;
    const std::size_t n_col = 6;
    const std::size_t n_x_local = n_row / num_localities;
    hpxfft::fft2D::shared::vector_2d values_vec(n_row, n_col, 0.0);

    for (std::size_t i = 0; i < n_row; ++i)
    {
        values_vec(i, 0) = 1.0;
        values_vec(i, 1) = 2.0;
        values_vec(i, 2) = 3.0;
        values_vec(i, 3) = 4.0;
    }

    // expected output
    hpxfft::fft2D::shared::vector_2d expected_output(n_x_local, n_col, 0.0);

    expected_output(0, 0) = 40.0;
    expected_output(0, 2) = -8.0;
    expected_output(0, 3) = 8.0;
    expected_output(0, 4) = -8.0;

    // Computation
    hpxfft::fft2D::shared::naive fft;
    std::string plan_flag = "estimate";
    fft.initialize(std::move(values_vec), plan_flag);
    values_vec = fft.fft_2d_r2c();
    auto total = fft.get_measurement(std::string("total"));
    REQUIRE(total >= 0.0);
    REQUIRE(values_vec == expected_output);

    // against the naive DFT with the strided and the transposing column strategy
    auto run = [](hpxfft::fft2D::shared::vector_2d input,
                  const std::string &flag,
                  std::size_t ny,
                  check::column_strategy strategy)
    {
        hpxfft::fft2D::shared::naive fft;
        fft.initialize(std::move(input), flag, ny, strategy);
        return fft.fft_2d_r2c();
    };
    check::against_reference_2d(run);
    check::automatic_matches_strided_2d(run);
    check::few_stacks_2d(run);

    // an odd row length cannot be addressed in whole complex values
    {
        hpxfft::fft2D::shared::naive fft;
        CHECK_THROWS_AS(fft.initialize(hpxfft::fft2D::shared::vector_2d(4, 7, 0.0), "estimate", 4),
                        std::invalid_argument);
    }

    return hpx::finalize();
}

TEST_CASE("shared naive fft 2d r2c runs and produces correct output", "[shared naive][fft]")
{
    hpx::init(&entrypoint_test1, 0, nullptr);
}
