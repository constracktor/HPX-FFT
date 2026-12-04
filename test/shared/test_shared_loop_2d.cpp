#include "../../core/include/hpxfft/2D/shared/loop.hpp"
#include "../../core/include/hpxfft/util/print_vector_2d.hpp"
#include "../common/reference_dft.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <hpx/hpx_init.hpp>
#include <stdexcept>
#include <string>

using hpxfft::fft2D::shared::loop;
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
    /*
    hpxfft::fft2D::shared::loop fft1;
    unsigned plan_flag = FFTW_ESTIMATE;
    fft1.initialize(std::move(values_vec), plan_flag);
    hpxfft::fft2D::shared::vector_2d out1 = fft1.fft_2d_r2c_seq();
    auto total = fft1.get_measurement(std::string("total"));
    REQUIRE(total >= 0.0);
    REQUIRE(out1 == expected_output);
    */
    hpxfft::fft2D::shared::loop fft2;
    std::string plan_flag = "estimate";
    fft2.initialize(std::move(values_vec), plan_flag);
    hpxfft::fft2D::shared::vector_2d out2 = fft2.fft_2d_r2c_par();
    auto total = fft2.get_measurement(std::string("total"));
    auto flops = fft2.get_measurement(std::string("plan_flops"));
    REQUIRE(total >= 0.0);
    REQUIRE(out2 == expected_output);

    // against the naive DFT; the columns are transformed in blocks (32 columns with a tail block, or fewer in total)
    const std::size_t shapes[][2] = { { 12, 10 }, { 1, 10 }, { 5, 62 }, { 9, 64 }, { 4, 126 }, { 8, 70 }, { 6, 130 } };
    for (const auto &shape : shapes)
    {
        const std::size_t nx = shape[0];
        const std::size_t ny = shape[1];
        const std::size_t dcy = ny / 2 + 1;
        reference::rfft2 ref(nx, ny);
        for (int variant = 0; variant < 8; ++variant)
        {
            // strided and tiled columns, estimate and measure plans, sequential and parallel transform
            const bool tiled = variant >= 4;
            const auto strategy = tiled ? loop::column_strategy::tiled : loop::column_strategy::strided;
            const bool par = variant % 2 == 1;
            const std::string flag = variant % 4 < 2 ? "estimate" : "measure";
            hpxfft::fft2D::shared::vector_2d input(nx, 2 * dcy, 0.0);
            for (std::size_t x = 0; x < nx; ++x)
            {
                for (std::size_t y = 0; y < ny; ++y)
                {
                    input(x, y) = reference::input_value(x, y, 0);
                }
            }
            loop fft;
            fft.initialize(std::move(input), flag, ny, strategy);
            hpxfft::fft2D::shared::vector_2d out = par ? fft.fft_2d_r2c_par() : fft.fft_2d_r2c_seq();
            double max_error = 0.0;
            for (std::size_t x = 0; x < nx; ++x)
            {
                for (std::size_t y = 0; y < dcy; ++y)
                {
                    const reference::cplx expected = ref.at(x, y);
                    max_error =
                        std::max(max_error, std::abs(reference::cplx(out(x, 2 * y), out(x, 2 * y + 1)) - expected));
                }
            }
            INFO("nx " << nx << " ny " << ny << (par ? " par " : " seq ") << flag << (tiled ? " tiled" : " strided"));
            CHECK(max_error < 1e-9);
            // only the tiled strategy transposes
            CHECK((fft.get_measurement("first_trans") > 0.0) == tiled);
            CHECK((fft.get_measurement("second_trans") > 0.0) == tiled);
            CHECK(fft.get_measurement("plan_flops") > 0.0);
        }
    }

    // an odd row length cannot be addressed in whole complex values
    {
        loop fft;
        CHECK_THROWS_AS(fft.initialize(hpxfft::fft2D::shared::vector_2d(4, 7, 0.0), "estimate", 4),
                        std::invalid_argument);
    }

    // the automatic strategy transposes for columns longer than the L2 cache (more than 32768 complex values) and gives
    // the same result as the strided strategy otherwise
    {
        const std::size_t n_row = 40'000;
        const std::size_t n_col = 8;
        auto make_input = [&]()
        {
            hpxfft::fft2D::shared::vector_2d input(n_row, n_col, 0.0);
            for (std::size_t x = 0; x < n_row; ++x)
            {
                for (std::size_t y = 0; y < 6; ++y)
                {
                    input(x, y) = reference::input_value(x, y, 0);
                }
            }
            return input;
        };
        loop automatic, strided;
        automatic.initialize(make_input(), "estimate", 6);
        strided.initialize(make_input(), "estimate", 6, loop::column_strategy::strided);
        const auto out_automatic = automatic.fft_2d_r2c_par();
        const auto out_strided = strided.fft_2d_r2c_par();
        CHECK(automatic.get_measurement("second_trans") > 0.0);
        CHECK(strided.get_measurement("second_trans") == 0.0);
        double max_error = 0.0, max_abs = 0.0;
        for (std::size_t x = 0; x < n_row; ++x)
        {
            for (std::size_t y = 0; y < n_col; ++y)
            {
                max_error = std::max(max_error, std::abs(out_automatic(x, y) - out_strided(x, y)));
                max_abs = std::max(max_abs, std::abs(out_strided(x, y)));
            }
        }
        CHECK(max_error < 1e-9 * max_abs);

        // a short matrix stays strided
        loop small;
        small.initialize(hpxfft::fft2D::shared::vector_2d(16, 8, 1.0), "estimate", 6);
        small.fft_2d_r2c_par();
        CHECK(small.get_measurement("second_trans") == 0.0);
    }

    return hpx::finalize();
}

TEST_CASE("shared loop fft 2d r2c seq and par runs and produces correct output", "[shared loop][fft]")
{
    hpx::init(&entrypoint_test1, 0, nullptr);
}
