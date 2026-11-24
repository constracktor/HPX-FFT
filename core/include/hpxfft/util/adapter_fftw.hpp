#ifndef fftw_adapter_H_INCLUDED
#define fftw_adapter_H_INCLUDED

#include <fftw3.h>
#include <mutex>
#include <stdexcept>
#include <string>

// Enums for fftw integration
namespace hpxfft::util::fftw_adapter
{
enum class direction { forward = FFTW_FORWARD, backward = FFTW_BACKWARD };

enum class plan_flag {
    estimate = FFTW_ESTIMATE,
    measure = FFTW_MEASURE,
    patient = FFTW_PATIENT,
    exhaustive = FFTW_EXHAUSTIVE
};

// The FFTW planner is not thread-safe (only fftw_execute is): every planner call of this library (planning,
// destroying plans, cleanup, wisdom import/export) holds this mutex. Lock it as well when calling such FFTW
// functions directly while HPX-FFT objects may be planning on other threads.
std::mutex &planner_mutex();

// Process-wide reference count of the live HPX-FFT objects: every guard increments it on construction and decrements
// it on destruction, and the destruction of the last live guard calls fftw_cleanup() (which invalidates all plans and
// discards the wisdom). Destroying one object therefore never invalidates the plans of another one that is still
// alive. Place it as the first data member of a class that owns plans, so the plans are destroyed before it runs.
struct cleanup_guard
{
    cleanup_guard();
    cleanup_guard(const cleanup_guard &) = delete;
    cleanup_guard &operator=(const cleanup_guard &) = delete;

    ~cleanup_guard();
};

inline plan_flag string_to_fftw_plan_flag(const std::string &flag_str)
{
    if (flag_str == "estimate")
    {
        return plan_flag::estimate;
    }
    else if (flag_str == "measure")
    {
        return plan_flag::measure;
    }
    else if (flag_str == "patient")
    {
        return plan_flag::patient;
    }
    else if (flag_str == "exhaustive")
    {
        return plan_flag::exhaustive;
    }
    else
    {
        throw std::invalid_argument("Invalid FFTW plan flag string");
    }
}

struct r2c_1d
{
  public:
    void plan(int dim_r, std::string plan_flag, double *in, fftw_complex *out);

    void execute(double *in, fftw_complex *out);

    void flops(double *add, double *mul, double *fma);

    void print_plan(FILE *stream);

    r2c_1d() = default;

    // owns an FFTW plan: not copyable (a copy would destroy the plan twice), movable (the source is left unplanned)
    r2c_1d(const r2c_1d &) = delete;
    r2c_1d &operator=(const r2c_1d &) = delete;
    r2c_1d(r2c_1d &&other) noexcept;
    r2c_1d &operator=(r2c_1d &&other) noexcept;

    ~r2c_1d();

  private:
    // null until planned: an adapter that never planned (initialize threw) must be destructible
    fftw_plan plan_r2c_1d_ = nullptr;
};

struct c2c_1d
{
  public:
    void plan(int dim_c, std::string plan_flag, fftw_complex *in, fftw_complex *out, fftw_adapter::direction direction);

    void execute(fftw_complex *in, fftw_complex *out);

    void flops(double *add, double *mul, double *fma);

    void print_plan(FILE *stream);

    c2c_1d() = default;

    // owns an FFTW plan: not copyable (a copy would destroy the plan twice), movable (the source is left unplanned)
    c2c_1d(const c2c_1d &) = delete;
    c2c_1d &operator=(const c2c_1d &) = delete;
    c2c_1d(c2c_1d &&other) noexcept;
    c2c_1d &operator=(c2c_1d &&other) noexcept;

    ~c2c_1d();

  private:
    fftw_plan plan_c2c_1d_ = nullptr;
};

// Batch of `howmany` strided 1D c2c transforms of length `dim_c` (FFTW "many" plan): transform k reads and writes the
// values in[k * dist + j * stride], j < dim_c. With dist = 1 and stride = row length the plan transforms the columns of
// a row-major matrix in place and without a transpose: FFTW gathers a few adjacent columns into a small buffer,
// transforms them and scatters them back. The plan can be executed on any array with the same layout and alignment.
struct c2c_many
{
  public:
    void plan(int dim_c,
              int howmany,
              int stride,
              int dist,
              std::string plan_flag,
              fftw_complex *in,
              fftw_complex *out,
              fftw_adapter::direction direction);

    void execute(fftw_complex *in, fftw_complex *out);

    void flops(double *add, double *mul, double *fma);

    void print_plan(FILE *stream);

    c2c_many() = default;

    // owns an FFTW plan: not copyable (a copy would destroy the plan twice), movable (the source is left unplanned)
    c2c_many(const c2c_many &) = delete;
    c2c_many &operator=(const c2c_many &) = delete;
    c2c_many(c2c_many &&other) noexcept;
    c2c_many &operator=(c2c_many &&other) noexcept;

    ~c2c_many();

  private:
    fftw_plan plan_c2c_many_ = nullptr;
};
}  // namespace hpxfft::util::fftw_adapter
#endif  // fftw_adapter_H_INCLUDED
