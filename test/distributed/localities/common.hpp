#pragma once
// Shared by the files of the multi-locality test: parameters, reporting and the helpers of all modes
#include "../../common/reference_dft.hpp"
#include "hpxfft/2D/distributed/agas.hpp"
#include "hpxfft/2D/distributed/loop.hpp"
#include "hpxfft/2D/shared/agas.hpp"
#include "hpxfft/2D/shared/loop.hpp"
#include "hpxfft/2D/shared/naive.hpp"
#include "hpxfft/2D/shared/opt.hpp"
#include "hpxfft/2D/shared/sync.hpp"
#include "hpxfft/3D/distributed/loop.hpp"
#include "hpxfft/3D/shared/loop.hpp"
#include "hpxfft/3D/shared/naive.hpp"
#include "hpxfft/3D/shared/sync.hpp"
#include "hpxfft/util/adapter_fftw.hpp"
#include "hpxfft/util/check_shape.hpp"
#include "hpxfft/util/fftw_wisdom.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <hpx/hpx_init.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dist_test
{
// value of the unused padding of every row: any path that reads it as data gives wrong results
inline constexpr double kPad = 1.0e6;

inline int g_failed = 0;
inline std::string g_error;  // message of the exception that rejected initialize
// when set, report() appends to it instead of printing (modes that run several cases print one line per locality)
inline std::string *g_steps = nullptr;

// barriers of one process need distinct names when a mode runs several cases: a barrier name is only unregistered
// asynchronously
inline std::string barrier_name(const char *name)
{
    static std::size_t counter = 0;
    return std::string(name) + "_" + std::to_string(counter++);
}

struct params
{
    std::string mode, run;
    std::size_t nx, ny, nz;
    bool transposed, expect_throw, uneven_x;
    bool call_twice = false;   // transform a second time without initialize: must throw std::logic_error
    bool late_setter = false;  // set_transposed_output changed after initialize: the transform must throw
    std::string expect_msg;    // with --expect_throw: text the error message must contain
    long size_arg = -1;        // size passed to initialize instead of nz / ny (-1: the true size)
};

inline void report(const params &p, std::size_t me, bool ok, const std::string &what);

// pass only if initialize threw an error with the expected message (a throw for another reason must not pass)
inline void report_rejection(const params &p, std::size_t me, bool initialized)
{
    const bool msg_ok = p.expect_msg.empty() || g_error.find(p.expect_msg) != std::string::npos;
    report(p, me, !initialized && msg_ok, initialized ? "accepted an invalid size" : "rejected: " + g_error);
}

inline void report(const params &p, std::size_t me, bool ok, const std::string &what)
{
    if (!ok)
    {
        g_failed = 1;
    }
    if (g_steps != nullptr)
    {
        *g_steps += std::string(ok ? " [ok " : " [FAIL ") + p.mode + " run=" + p.run + " " + what + "]";
        return;
    }
    std::printf("%s locality %zu %s %zux%zux%zu run=%s transposed=%d %s\n",
                ok ? "PASS" : "FAIL",
                me,
                p.mode.c_str(),
                p.nx,
                p.ny,
                p.nz,
                p.run.c_str(),
                int(p.transposed),
                what.c_str());
    std::fflush(stdout);
}

// result of the second transform with --call_twice (ok and nothing to add without it)
struct second_call
{
    bool ok = true;
    std::string what;
};

// with --call_twice: the transform called again without a new initialize must throw std::logic_error (on every
// locality: the check is local, before any communication)
template <typename Transform>
second_call call_again(const params &p, Transform &&transform)
{
    second_call r;
    if (!p.call_twice)
    {
        return r;
    }
    try
    {
        transform();
        r.ok = false;
        r.what = " second_call=accepted";
    }
    catch (const std::logic_error &e)
    {
        r.ok = std::string(e.what()).find("needs a preceding initialize") != std::string::npos;
        r.what = std::string(" second_call=") + (r.ok ? "rejected" : "wrong_error: ") + (r.ok ? "" : e.what());
    }
    return r;
}

// running maximum of the errors; a NaN error counts as infinite (std::max would silently drop it)
inline double worse(const double worst, const double err) { return std::isnan(err) ? HUGE_VAL : std::max(worst, err); }

// compare a block (nx_b x ny_b x nz_b complex numbers stored interleaved) with reference(i, j, k)
template <typename Vec, typename Ref>
bool compare_block(
    const Vec &out, std::size_t n0, std::size_t n1, std::size_t n2, double scale, Ref ref, std::string &what)
{
    if (out.n_x() != n0 || out.n_y() != n1 || out.n_z() != 2 * n2)
    {
        what = "shape " + std::to_string(out.n_x()) + "x" + std::to_string(out.n_y()) + "x" + std::to_string(out.n_z())
               + " expected " + std::to_string(n0) + "x" + std::to_string(n1) + "x" + std::to_string(2 * n2);
        return false;
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < n0; ++i)
    {
        for (std::size_t j = 0; j < n1; ++j)
        {
            for (std::size_t k = 0; k < n2; ++k)
            {
                const reference::cplx e = ref(i, j, k);
                worst = worse(worst, std::abs(reference::cplx(out(i, j, 2 * k), out(i, j, 2 * k + 1)) - e));
            }
        }
    }
    what = "max_rel_err=" + std::to_string(worst / scale);
    return worst / scale < 1e-10;
}

template <typename Fft>
bool initialize_3d(Fft &f, hpxfft::fft3D::distributed::vector_3d &&v, const params &p)
{
    f.set_transposed_output(p.transposed);
    f.set_hierarchical_parameters(2, 0);
    try
    {
        f.initialize(std::move(v), p.run, "estimate", p.size_arg >= 0 ? std::size_t(p.size_arg) : p.nz);
    }
    catch (const std::exception &e)
    {
        g_error = e.what();
        return false;
    }
    return true;
}

// the test program splits the input evenly unless --uneven_x asks for an uneven first block
inline void require_divisible(const std::size_t n, const std::size_t parts, const char *what)
{
    if (n % parts != 0)
    {
        throw std::invalid_argument(std::string(what) + " must be divisible by the number of localities");
    }
}

// the cases (one function per --mode), each in its own file
void run_3d(const params &p, bool pencil);
void run_shared(const params &p);
void run_shared_2d(const params &p);
void run_agas_2d(const params &p);
void run_helpers(const params &p);
void run_2d(const params &p);
void run_reuse(const params &p);
void run_wisdom(const params &p);
void run_shape(const params &p);
void run_measurements(const params &p);
void run_getters(const params &p);

// 2D loop: build the input block of this locality and initialize it (false if initialize rejected the input), and
// compare the result with the reference
bool initialize_2d(hpxfft::fft2D::distributed::loop &f, const params &p);
void check_2d(const params &p, hpxfft::fft2D::distributed::vector_2d &out, const second_call &again = {});
}  // namespace dist_test
