// Small utilities: FFTW plan flag parsing, vector bounds/serialization/comparison helpers
#include "../../core/include/hpxfft/util/adapter_fftw.hpp"
#include "../../core/include/hpxfft/util/blocks.hpp"
#include "../../core/include/hpxfft/util/real_length.hpp"
#include "../../core/include/hpxfft/util/transpose.hpp"
#include "../../core/include/hpxfft/util/vector_2d.hpp"
#include "../../core/include/hpxfft/util/vector_3d.hpp"
#include "../common/reference_dft.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <hpx/serialization/input_archive.hpp>
#include <hpx/serialization/output_archive.hpp>
#include <hpx/serialization/serialize.hpp>
#include <type_traits>
#include <utility>
#include <vector>

namespace fa = hpxfft::util::fftw_adapter;

TEST_CASE("FFTW plan flag strings", "[util][adapter]")
{
    REQUIRE(fa::string_to_fftw_plan_flag("estimate") == fa::plan_flag::estimate);
    REQUIRE(fa::string_to_fftw_plan_flag("measure") == fa::plan_flag::measure);
    REQUIRE(fa::string_to_fftw_plan_flag("patient") == fa::plan_flag::patient);
    REQUIRE(fa::string_to_fftw_plan_flag("exhaustive") == fa::plan_flag::exhaustive);
    REQUIRE_THROWS_AS(fa::string_to_fftw_plan_flag("bogus"), std::invalid_argument);
}

TEST_CASE("vector_2d checked access and comparison", "[vector_2d]")
{
    const hpxfft::util::vector_2d<double> c(2, 3, 1.0);
    REQUIRE(c.at(1, 2) == 1.0);
    REQUIRE_THROWS_AS(c.at(2, 3), std::runtime_error);
    hpxfft::util::vector_2d<double> a(2, 3, 1.0), b(3, 2, 1.0);
    REQUIRE_FALSE(a == b);
    a.at(0, 0) = 5.0;
    REQUIRE(a.at(0, 0) == 5.0);
    REQUIRE_FALSE(a == c);
}

TEST_CASE("vector_2d swap and serialization round trip", "[vector_2d]")
{
    hpxfft::util::vector_2d<double> a(2, 3, 1.5), b(1, 1, 7.0);
    swap(a, b);
    REQUIRE(a.n_row() == 1);
    REQUIRE(b.n_col() == 3);

    std::vector<char> buffer;
    {
        hpx::serialization::output_archive oa(buffer);
        oa << b;
    }
    hpxfft::util::vector_2d<double> restored;
    {
        hpx::serialization::input_archive ia(buffer);
        ia >> restored;
    }
    REQUIRE(restored == b);
}

namespace
{
// element type that counts its live instances: shows that a vector_2d destroys (frees) its elements
struct counted
{
    inline static long alive = 0;
    double v = 0.0;

    counted() { ++alive; }

    counted(const counted &o) :
        v(o.v)
    {
        ++alive;
    }

    counted &operator=(const counted &) = default;

    ~counted() { --alive; }
};

template <typename T>
bool is_empty(const hpxfft::util::vector_2d<T> &v)
{
    return v.size() == 0 && v.data() == nullptr && v.n_row() == 0 && v.n_col() == 0 && v.begin() == v.end();
}

template <typename T>
hpxfft::util::vector_2d<T> round_trip(const hpxfft::util::vector_2d<T> &src, hpxfft::util::vector_2d<T> target)
{
    std::vector<char> buffer;
    {
        hpx::serialization::output_archive oa(buffer);
        oa << src;
    }
    {
        hpx::serialization::input_archive ia(buffer);
        ia >> target;
    }
    return target;
}
}  // namespace

static_assert(std::is_nothrow_move_constructible_v<hpxfft::util::vector_2d<double>>);
static_assert(std::is_nothrow_move_assignable_v<hpxfft::util::vector_2d<double>>);
static_assert(std::is_nothrow_swappable_v<hpxfft::util::vector_2d<double>>);
static_assert(std::is_copy_assignable_v<hpxfft::util::vector_2d<double>>);

TEST_CASE("vector_2d move leaves the source empty", "[vector_2d]")
{
    hpxfft::util::vector_2d<double> a(2, 3, 1.5);
    const double *buffer = a.data();
    hpxfft::util::vector_2d<double> b(std::move(a));
    REQUIRE(is_empty(a));
    REQUIRE(b.data() == buffer);  // the buffer is stolen, not copied
    REQUIRE(b.n_row() == 2);
    REQUIRE(b.n_col() == 3);
    REQUIRE(b(1, 2) == 1.5);

    hpxfft::util::vector_2d<double> c(4, 4, 2.0);
    c = std::move(b);
    REQUIRE(is_empty(b));
    REQUIRE(c.data() == buffer);
    REQUIRE(c.size() == 6);

    // a moved-from vector can be copied, moved, assigned to and destroyed
    hpxfft::util::vector_2d<double> d(a);
    REQUIRE(is_empty(d));
    hpxfft::util::vector_2d<double> e(std::move(a));
    REQUIRE(is_empty(e));
    e = a;
    REQUIRE(is_empty(e));
    a = hpxfft::util::vector_2d<double>(1, 2, 3.0);
    REQUIRE(a.size() == 2);
    REQUIRE(a(0, 1) == 3.0);
    b = c;
    REQUIRE(b == c);
}

TEST_CASE("vector_2d copy and self assignment", "[vector_2d]")
{
    const hpxfft::util::vector_2d<double> src(2, 3, 1.0);
    hpxfft::util::vector_2d<double> a(5, 1, 4.0);
    a = src;  // copy assignment from a const vector: deep copy, src unchanged
    REQUIRE(a == src);
    REQUIRE(a.data() != src.data());
    REQUIRE(src.size() == 6);
    a(0, 0) = 9.0;
    REQUIRE(src(0, 0) == 1.0);

    // copy construction sizes from the source
    hpxfft::util::vector_2d<double> b(a);
    REQUIRE(b == a);
    REQUIRE(b.size() == 6);
    REQUIRE(b.data() != a.data());

    // self copy and self move assignment keep the contents (through references: no self-move warnings)
    hpxfft::util::vector_2d<double> &alias = a;
    const double *buffer = a.data();
    a = alias;
    REQUIRE(a.data() == buffer);
    REQUIRE(a(0, 0) == 9.0);
    a = std::move(alias);
    REQUIRE(a.data() == buffer);
    REQUIRE(a.size() == 6);
    REQUIRE(a(0, 0) == 9.0);
}

TEST_CASE("vector_2d destroys its elements", "[vector_2d]")
{
    REQUIRE(counted::alive == 0);
    {
        hpxfft::util::vector_2d<counted> a(2, 3);
        REQUIRE(counted::alive == 6);
        hpxfft::util::vector_2d<counted> b(a);
        REQUIRE(counted::alive == 12);
        hpxfft::util::vector_2d<counted> c(std::move(b));  // no new elements
        REQUIRE(counted::alive == 12);
        c = hpxfft::util::vector_2d<counted>(1, 1);  // the old buffer of c is freed
        REQUIRE(counted::alive == 7);
        a = c;  // the old buffer of a is freed
        REQUIRE(counted::alive == 2);
        c = std::move(a);
        REQUIRE(counted::alive == 1);
    }
    REQUIRE(counted::alive == 0);
}

TEST_CASE("vector_2d serialization into empty and non-empty targets", "[vector_2d]")
{
    hpxfft::util::vector_2d<double> src(3, 2);
    for (std::size_t i = 0; i < src.size(); ++i)
    {
        src.data()[i] = 0.5 * double(i);
    }
    REQUIRE(round_trip(src, hpxfft::util::vector_2d<double>()) == src);
    // the target buffer (of another size) is replaced
    hpxfft::util::vector_2d<double> restored = round_trip(src, hpxfft::util::vector_2d<double>(7, 5, 1.0));
    REQUIRE(restored == src);
    REQUIRE(restored.size() == 6);
    // an empty (e.g. moved-from) vector round-trips to an empty one
    hpxfft::util::vector_2d<double> moved(std::move(src));
    REQUIRE(is_empty(round_trip(src, hpxfft::util::vector_2d<double>(2, 2, 1.0))));
}

TEST_CASE("vector_3d checked access, rearrange and comparison", "[vector_3d]")
{
    const hpxfft::util::vector_3d<double> c(2, 3, 4, 1.0);
    REQUIRE(c.at(1, 2, 3) == 1.0);
    REQUIRE_THROWS_AS(c.at(2, 0, 0), std::runtime_error);
    hpxfft::util::vector_3d<double> a(2, 3, 4, 1.0);
    REQUIRE_THROWS_AS(a.rearrange(5, 5, 5), std::runtime_error);
    a.rearrange(4, 3, 2);
    REQUIRE_FALSE(a == c);
    hpxfft::util::vector_3d<double> d(2, 3, 4, 2.0);
    REQUIRE_FALSE(c == d);
}

TEST_CASE("block_offsets splits any n into blocks that differ by at most one", "[util][blocks]")
{
    using hpxfft::util::block_offsets;
    REQUIRE(block_offsets(12, 4) == std::vector<std::size_t>{ 0, 3, 6, 9, 12 });
    REQUIRE(block_offsets(10, 4) == std::vector<std::size_t>{ 0, 3, 6, 8, 10 });
    REQUIRE(block_offsets(3, 5) == std::vector<std::size_t>{ 0, 1, 2, 3, 3, 3 });
    REQUIRE(block_offsets(7, 1) == std::vector<std::size_t>{ 0, 7 });
    REQUIRE(block_offsets(0, 3) == std::vector<std::size_t>{ 0, 0, 0, 0 });
}

TEST_CASE("real_length derives or validates the real row length", "[util][real_length]")
{
    using hpxfft::util::real_length;
    REQUIRE(real_length(5, 0, "nz") == 8);  // even length derived from 5 complex values
    REQUIRE(real_length(5, 9, "nz") == 9);  // odd length 9 also gives 5 complex values
    REQUIRE(real_length(1, 1, "nz") == 1);
    REQUIRE_THROWS_WITH(real_length(5, 6, "nz"), Catch::Matchers::ContainsSubstring("nz does not match"));
    REQUIRE_THROWS_AS(real_length(5, 12, "ny"), std::invalid_argument);
}

TEST_CASE("transpose_complex transposes complex matrices with padded leading dimensions")
{
    // shapes around the tile edge, with leading dimensions larger than the matrix
    const std::size_t shapes[][2] = {
        { 1, 1 }, { 1, 9 }, { 9, 1 }, { 7, 8 }, { 8, 8 }, { 8, 9 }, { 17, 33 }, { 64, 5 }
    };
    for (const auto &shape : shapes)
    {
        const std::size_t rows = shape[0];
        const std::size_t cols = shape[1];
        const std::size_t src_ld = 2 * cols + 6;
        const std::size_t dst_ld = 2 * rows + 4;
        std::vector<double> src(rows * src_ld, -1.0);
        std::vector<double> dst(cols * dst_ld, -1.0);
        for (std::size_t r = 0; r < rows; ++r)
        {
            for (std::size_t c = 0; c < cols; ++c)
            {
                src[r * src_ld + 2 * c] = double(r * 1000 + c);
                src[r * src_ld + 2 * c + 1] = double(r * 1000 + c) + 0.5;
            }
        }
        hpxfft::util::transpose_complex(src.data(), src_ld, dst.data(), dst_ld, rows, cols);
        bool equal = true;
        for (std::size_t c = 0; c < cols; ++c)
        {
            for (std::size_t r = 0; r < rows; ++r)
            {
                equal = equal && dst[c * dst_ld + 2 * r] == double(r * 1000 + c)
                        && dst[c * dst_ld + 2 * r + 1] == double(r * 1000 + c) + 0.5;
            }
            // the padding of the destination rows is not written
            for (std::size_t k = 2 * rows; k < dst_ld; ++k)
            {
                equal = equal && dst[c * dst_ld + k] == -1.0;
            }
        }
        INFO("rows " << rows << " cols " << cols);
        CHECK(equal);
    }
}

static_assert(!std::is_copy_constructible_v<fa::c2c_many>);
static_assert(!std::is_copy_assignable_v<fa::c2c_many>);
static_assert(std::is_nothrow_move_constructible_v<fa::c2c_many>);
static_assert(std::is_nothrow_move_assignable_v<fa::c2c_many>);

namespace
{
using cplx = std::complex<double>;

fftw_complex *as_fftw(std::vector<cplx> &v) { return reinterpret_cast<fftw_complex *>(v.data()); }

std::vector<cplx> test_values(std::size_t count)
{
    std::vector<cplx> v(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        v[i] = cplx(reference::input_value(i, 1, 2), reference::input_value(3, i, 4));
    }
    return v;
}

double max_difference(const std::vector<cplx> &a, const std::vector<cplx> &b)
{
    double d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        d = std::max(d, std::abs(a[i] - b[i]));
    }
    return d;
}
}  // namespace

TEST_CASE("c2c_many transforms strided batches in place like the DFT reference", "[util][adapter][c2c_many]")
{
    // { transform length, howmany, stride, dist }: columns of a row-major matrix (stride = row length, dist 1),
    // contiguous rows (stride 1, dist = length) and padded layouts with gaps between the transforms
    struct layout
    {
        int n, howmany, stride, dist;
    };

    const layout layouts[] = { { 8, 5, 5, 1 },   { 12, 7, 7, 1 }, { 1, 4, 4, 1 },  { 9, 1, 1, 9 },
                               { 10, 6, 1, 10 }, { 6, 3, 1, 8 },  { 7, 4, 10, 1 }, { 64, 33, 33, 1 } };
    for (const char *flag : { "estimate", "measure" })
    {
        for (const auto &l : layouts)
        {
            const std::size_t count = std::size_t(l.n - 1) * l.stride + std::size_t(l.howmany - 1) * l.dist + 1;
            const std::vector<cplx> input = test_values(count);
            // measure overwrites the planning arrays: plan on scratch, execute on the data
            std::vector<cplx> scratch(count);
            fa::c2c_many plan;
            plan.plan(
                l.n, l.howmany, l.stride, l.dist, flag, as_fftw(scratch), as_fftw(scratch), fa::direction::forward);

            std::vector<cplx> expected = input;
            for (int k = 0; k < l.howmany; ++k)
            {
                reference::dft_inplace(expected, std::size_t(k) * l.dist, std::size_t(l.stride), std::size_t(l.n));
            }
            std::vector<cplx> data = input;
            plan.execute(as_fftw(data), as_fftw(data));
            INFO("flag " << flag << " n " << l.n << " howmany " << l.howmany << " stride " << l.stride << " dist "
                         << l.dist);
            CHECK(max_difference(data, expected) < 1e-10);

            // the plan runs on any array of the same layout, and elements between the transforms stay untouched
            std::vector<cplx> other = input;
            plan.execute(as_fftw(other), as_fftw(other));
            CHECK(max_difference(other, expected) < 1e-10);
        }
    }
}

TEST_CASE("c2c_many forward then backward gives the input times n", "[util][adapter][c2c_many]")
{
    const int n = 16, howmany = 6, stride = 6, dist = 1;
    const std::vector<cplx> input = test_values(n * howmany);
    std::vector<cplx> scratch(n * howmany), data = input;
    fa::c2c_many forward, backward;
    forward.plan(n, howmany, stride, dist, "estimate", as_fftw(scratch), as_fftw(scratch), fa::direction::forward);
    backward.plan(n, howmany, stride, dist, "estimate", as_fftw(scratch), as_fftw(scratch), fa::direction::backward);
    forward.execute(as_fftw(data), as_fftw(data));
    backward.execute(as_fftw(data), as_fftw(data));
    std::vector<cplx> expected = input;
    for (auto &v : expected)
    {
        v *= double(n);
    }
    CHECK(max_difference(data, expected) < 1e-10);
}

TEST_CASE("c2c_many out-of-place plans leave the input untouched", "[util][adapter][c2c_many]")
{
    const int n = 8, howmany = 4, stride = 4, dist = 1;
    const std::vector<cplx> input = test_values(n * howmany);
    std::vector<cplx> in = input, out(n * howmany), scratch_in(n * howmany), scratch_out(n * howmany);
    fa::c2c_many plan;
    plan.plan(n, howmany, stride, dist, "estimate", as_fftw(scratch_in), as_fftw(scratch_out), fa::direction::forward);
    plan.execute(as_fftw(in), as_fftw(out));
    std::vector<cplx> expected = input;
    for (int k = 0; k < howmany; ++k)
    {
        reference::dft_inplace(expected, std::size_t(k), std::size_t(stride), std::size_t(n));
    }
    CHECK(in == input);
    CHECK(max_difference(out, expected) < 1e-10);
}

TEST_CASE("c2c_many reports flops and prints its plan", "[util][adapter][c2c_many]")
{
    std::vector<cplx> scratch(8 * 4);
    fa::c2c_many plan;
    plan.plan(8, 4, 4, 1, "estimate", as_fftw(scratch), as_fftw(scratch), fa::direction::forward);
    double add = 0.0, mul = 0.0, fma = 0.0;
    plan.flops(&add, &mul, &fma);
    CHECK(add + mul + fma > 0.0);

    std::FILE *file = std::tmpfile();
    REQUIRE(file != nullptr);
    plan.print_plan(file);
    CHECK(std::ftell(file) > 0);
    std::fclose(file);
}

TEST_CASE("c2c_many owns its plan: move, re-plan and failed planning", "[util][adapter][c2c_many]")
{
    const int n = 8, howmany = 3, stride = 3, dist = 1;
    const std::vector<cplx> input = test_values(n * howmany);
    std::vector<cplx> expected = input;
    for (int k = 0; k < howmany; ++k)
    {
        reference::dft_inplace(expected, std::size_t(k), std::size_t(stride), std::size_t(n));
    }
    std::vector<cplx> scratch(n * howmany);
    auto run = [&](fa::c2c_many &plan)
    {
        std::vector<cplx> data = input;
        plan.execute(as_fftw(data), as_fftw(data));
        return max_difference(data, expected) < 1e-10;
    };

    fa::c2c_many a;
    a.plan(n, howmany, stride, dist, "estimate", as_fftw(scratch), as_fftw(scratch), fa::direction::forward);
    REQUIRE(run(a));

    // the moved-to adapter owns the plan; the moved-from one can be destroyed or planned again
    fa::c2c_many b(std::move(a));
    CHECK(run(b));
    a.plan(n, howmany, stride, dist, "estimate", as_fftw(scratch), as_fftw(scratch), fa::direction::forward);
    CHECK(run(a));

    fa::c2c_many c;
    c = std::move(b);
    CHECK(run(c));
    fa::c2c_many &alias = c;
    c = std::move(alias);  // self move keeps the plan
    CHECK(run(c));

    // planning again replaces the owned plan; an invalid flag or an impossible problem throws and keeps it
    c.plan(n, howmany, stride, dist, "measure", as_fftw(scratch), as_fftw(scratch), fa::direction::forward);
    CHECK(run(c));
    CHECK_THROWS_AS(
        c.plan(n, howmany, stride, dist, "bogus", as_fftw(scratch), as_fftw(scratch), fa::direction::forward),
        std::invalid_argument);
    CHECK(run(c));
    CHECK_THROWS_WITH(
        c.plan(-1, howmany, stride, dist, "estimate", as_fftw(scratch), as_fftw(scratch), fa::direction::forward),
        Catch::Matchers::ContainsSubstring("could not create"));
}
