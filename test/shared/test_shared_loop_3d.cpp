#include "../../core/include/hpxfft/3D/shared/loop.hpp"
#include "../../core/include/hpxfft/util/print_vector_3d.hpp"
#include "../common/reference_dft.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <hpx/hpx_init.hpp>
#include <stdexcept>
#include <string>

using hpxfft::fft3D::shared::loop;
using real = double;

int entrypoint_test1(int argc, char *argv[])
{
    // Parameters and Data structures
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    // choose dimensions consistent with the implementation:
    const std::size_t n_x = 3;
    const std::size_t n_y = 5;
    const std::size_t n_z_r = 4;
    const std::size_t n_z_c = n_z_r / 2 + 1;
    hpxfft::fft3D::shared::vector_3d values_vec(n_x, n_y, 2 * n_z_c, 0.0);

    for (std::size_t i = 0; i < n_x; ++i)
    {
        for (std::size_t j = 0; j < n_y; ++j)
        {
            for (std::size_t k = 0; k < n_z_r; ++k)
            {
                values_vec(i, j, k) = k;
            }
        }
    }

    // expected output
    hpxfft::fft3D::shared::vector_3d expected_output(n_x, n_y, 2 * n_z_c, 0.0);

    expected_output(0, 0, 0) = 90.0;
    expected_output(0, 0, 2) = -30.0;
    expected_output(0, 0, 3) = 30.0;
    expected_output(0, 0, 4) = -30.0;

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
    hpxfft::fft3D::shared::loop fft2;
    std::string plan_flag = "estimate";
    fft2.initialize(std::move(values_vec), plan_flag);
    hpxfft::fft3D::shared::vector_3d out2 = fft2.fft_3d_r2c_par();
    auto total = fft2.get_measurement(std::string("total"));
    auto flops = fft2.get_measurement(std::string("plan_flops"));
    REQUIRE(total >= 0.0);
    REQUIRE(out2 == expected_output);

    // against the naive DFT, with extents that are not equal and not powers of two
    const std::size_t shapes[][3] = { { 3, 5, 4 }, { 1, 4, 6 }, { 6, 4, 10 }, { 5, 7, 6 }, { 4, 9, 12 } };
    for (const auto &shape : shapes)
    {
        const std::size_t nx = shape[0];
        const std::size_t ny = shape[1];
        const std::size_t nz = shape[2];
        const std::size_t dcz = nz / 2 + 1;
        reference::rfft3 ref(nx, ny, nz);
        for (int variant = 0; variant < 4; ++variant)
        {
            // estimate and measure plans, sequential and parallel transform
            const bool par = variant % 2 == 1;
            const std::string flag = variant < 2 ? "estimate" : "measure";
            hpxfft::fft3D::shared::vector_3d input(nx, ny, 2 * dcz, 0.0);
            for (std::size_t x = 0; x < nx; ++x)
            {
                for (std::size_t y = 0; y < ny; ++y)
                {
                    for (std::size_t z = 0; z < nz; ++z)
                    {
                        input(x, y, z) = reference::input_value(x, y, z);
                    }
                }
            }
            loop fft;
            fft.initialize(std::move(input), flag, nz);
            hpxfft::fft3D::shared::vector_3d out = par ? fft.fft_3d_r2c_par() : fft.fft_3d_r2c_seq();
            double max_error = 0.0;
            for (std::size_t x = 0; x < nx; ++x)
            {
                for (std::size_t y = 0; y < ny; ++y)
                {
                    for (std::size_t z = 0; z < dcz; ++z)
                    {
                        const reference::cplx expected = ref.at(x, y, z);
                        max_error = std::max(
                            max_error, std::abs(reference::cplx(out(x, y, 2 * z), out(x, y, 2 * z + 1)) - expected));
                    }
                }
            }
            INFO("nx " << nx << " ny " << ny << " nz " << nz << (par ? " par " : " seq ") << flag);
            CHECK(max_error < 1e-9);
        }
    }

    // an odd row length cannot be addressed in whole complex values
    {
        loop fft;
        CHECK_THROWS_AS(fft.initialize(hpxfft::fft3D::shared::vector_3d(3, 4, 7, 0.0), "estimate", 4),
                        std::invalid_argument);
    }

    return hpx::finalize();
}

TEST_CASE("shared loop fft 3d r2c par runs and produces correct output", "[shared loop][3D][fft]")
{
    hpx::init(&entrypoint_test1, 0, nullptr);
}
