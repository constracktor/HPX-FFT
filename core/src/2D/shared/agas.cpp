#include "../../../include/hpxfft/2D/shared/agas.hpp"

#include "../../../include/hpxfft/util/real_length.hpp"
#include "../../../include/hpxfft/util/transform_guard.hpp"
#include "../../../include/hpxfft/util/transpose.hpp"
#include <algorithm>
#include <hpx/modules/components.hpp>

// HPX_REGISTER_COMPONENT() exposes the component creation
// through hpx::new_<>().
typedef hpx::components::component<hpxfft::fft2D::shared::agas_server> shared_agas_server_type;
HPX_REGISTER_COMPONENT(shared_agas_server_type, hpxfft_fft2D_shared_agas_server)

// HPX_REGISTER_ACTION() exposes the component member function
HPX_REGISTER_ACTION(hpxfft::fft2D::shared::agas_server::fft_2d_r2c_action, hpxfft_fft2D_shared_agas_fft_2d_r2c_action)
HPX_REGISTER_ACTION(hpxfft::fft2D::shared::agas_server::initialize_action, hpxfft_fft2D_shared_agas_initialize_action)

// FFT backend
void hpxfft::fft2D::shared::agas_server::fft_1d_r2c_inplace(const std::size_t i)
{
    fft_r2c_adapter_.execute(values_vec_.row(i), reinterpret_cast<fftw_complex *>(values_vec_.row(i)));
}

// 1D FFTs of the tile of {transpose_tile} rows [tile * transpose_tile, ...) of the transposed matrix. One action per
// tile rather than per row: every action invocation goes through AGAS, and tens of thousands of concurrent invocations
// from the continuations contend there and leave thousands of suspended HPX threads, each holding a stack.
void hpxfft::fft2D::shared::agas_server::fft_1d_c2c_inplace(const std::size_t tile)
{
    const std::size_t first = tile * hpxfft::util::transpose_tile;
    const std::size_t last = std::min(first + hpxfft::util::transpose_tile, dim_c_y_);
    for (std::size_t i = first; i < last; ++i)
    {
        fft_c2c_adapter_.execute(reinterpret_cast<fftw_complex *>(trans_values_vec_.row(i)),
                                 reinterpret_cast<fftw_complex *>(trans_values_vec_.row(i)));
    }
}

// Transposes the tile of {transpose_tile} rows [tile * transpose_tile, ...) of the transposed matrix: y-direction to
// x-direction, trans(y, x) = values(x, y), see transpose_complex
void hpxfft::fft2D::shared::agas_server::transpose_shared_y_to_x(const std::size_t tile)
{
    const std::size_t first = tile * hpxfft::util::transpose_tile;
    const std::size_t count = std::min(hpxfft::util::transpose_tile, dim_c_y_ - first);
    hpxfft::util::transpose_complex(values_vec_.row(0) + 2 * first,
                                    values_vec_.n_col(),
                                    trans_values_vec_.row(first),
                                    trans_values_vec_.n_col(),
                                    dim_c_x_,
                                    count);
}

// x-direction to y-direction for the same tile of rows of the transposed matrix: values(x, y) = trans(y, x)
void hpxfft::fft2D::shared::agas_server::transpose_shared_x_to_y(const std::size_t tile)
{
    const std::size_t first = tile * hpxfft::util::transpose_tile;
    const std::size_t count = std::min(hpxfft::util::transpose_tile, dim_c_y_ - first);
    hpxfft::util::transpose_complex(trans_values_vec_.row(first),
                                    trans_values_vec_.n_col(),
                                    values_vec_.row(0) + 2 * first,
                                    values_vec_.n_col(),
                                    count,
                                    dim_c_x_);
}

// c2c in x-direction of the columns of block `block`, in place on the rows
void hpxfft::fft2D::shared::agas_server::fft_c2c_columns_inplace(const std::size_t block)
{
    fft_c2c_columns_.execute(reinterpret_cast<fftw_complex *>(values_vec_.row(0)), block);
}

// 2D FFT algorithm: the columns are transformed in place through strided plans, or, for columns that exceed the L2
// cache, through the transposes of this variant
hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::agas_server::fft_2d_r2c()
{
    hpxfft::util::begin_transform(ready_, "fft_2d_r2c of the 2D shared agas");
    return transposing_ ? fft_2d_r2c_transposing() : fft_2d_r2c_strided();
}

// The continuations run inline (launch::sync) and only spawn the work with hpx::async, which stages it without a stack.
// An asynchronous continuation is created at once as an HPX thread with its own stack when its future becomes ready,
// and a continuation that returns a future keeps that thread until the returned future is ready: with tens of
// thousands of rows the stacks exceed vm.max_map_count (two mappings each) and HPX fails to allocate thread stacks.
hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::agas_server::fft_2d_r2c_strided()
{
    // one id for all actions (every get_id() replenishes the credits of the id through AGAS)
    const hpx::id_type self = get_id();
    // first dimension
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        // 1d FFT r2c in y-direction
        r2c_futures_[i] = hpx::async(fft_1d_r2c_inplace_action(), self, i);
    }
    // global synchronization: ready when all are done, failed if any failed (the futures that when_all yields
    // keep their errors)
    hpx::shared_future<void> all_r2c_futures =
        hpx::when_all(r2c_futures_)
            .then(hpx::launch::sync, [](hpx::future<vector_future> r) { hpx::wait_all(r.get()); })
            .share();
    // second dimension
    for (std::size_t block = 0; block < c2c_futures_.size(); ++block)
    {
        // 1D FFT in x-direction of a block of columns, in place
        c2c_futures_[block] = all_r2c_futures.then(
            hpx::launch::sync,
            [=, this](hpx::shared_future<void> r)
            {
                r.get();
                return hpx::async(fft_c2c_columns_inplace_action(), self, block);
            });
    }
    // global synchronization
    hpx::wait_all(c2c_futures_);

    return std::move(values_vec_);
}

// 2D FFT algorithm
hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::agas_server::fft_2d_r2c_transposing()
{
    // one id for all actions (every get_id() replenishes the credits of the id through AGAS)
    const hpx::id_type self = get_id();
    // first dimension
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        // 1d FFT r2c in y-direction
        r2c_futures_[i] = hpx::async(fft_1d_r2c_inplace_action(), self, i);
    }
    // global synchronization: ready when all are done, failed if any failed (the futures that when_all yields
    // keep their errors)
    hpx::shared_future<void> all_r2c_futures =
        hpx::when_all(r2c_futures_)
            .then(hpx::launch::sync, [](hpx::future<vector_future> r) { hpx::wait_all(r.get()); })
            .share();
    const std::size_t tiles = hpxfft::util::transpose_tiles(dim_c_y_);
    // transposes of a tile of rows from y-direction to x-direction
    for (std::size_t t = 0; t < tiles; ++t)
    {
        trans_y_to_x_futures_[t] = all_r2c_futures
                                       .then(
                                           hpx::launch::sync,
                                           [=, this](hpx::shared_future<void> r)
                                           {
                                               r.get();
                                               return hpx::async(transpose_shared_y_to_x_action(), self, t);
                                           })
                                       .share();
    }
    for (std::size_t t = 0; t < tiles; ++t)
    {
        // second dimension
        // 1D FFTs in x-direction of the rows of the tile
        c2c_futures_[t] = trans_y_to_x_futures_[t].then(
            hpx::launch::sync,
            [=, this](hpx::shared_future<void> r)
            {
                r.get();
                return hpx::async(fft_1d_c2c_inplace_action(), self, t);
            });
    }
    for (std::size_t t = 0; t < tiles; ++t)
    {
        // transpose from x-direction to y-direction once the 1D FFTs of the tile are done
        trans_x_to_y_futures_[t] = std::move(c2c_futures_[t])
                                       .then(
                                           hpx::launch::sync,
                                           [=, this](hpx::future<void> r)
                                           {
                                               r.get();
                                               return hpx::async(transpose_shared_x_to_y_action(), self, t);
                                           });
    }
    // global synchronization
    hpx::wait_all(trans_x_to_y_futures_);

    return std::move(values_vec_);
}

// initialization
void hpxfft::fft2D::shared::agas_server::initialize(hpxfft::fft2D::shared::vector_2d values_vec,
                                                    const std::string PLAN_FLAG,
                                                    const std::size_t ny,
                                                    const hpxfft::util::column_strategy strategy)
{
    // a failed initialize leaves the object without a transform to run
    ready_ = false;
    // move data into own data structure
    values_vec_ = std::move(values_vec);
    // parameters
    hpxfft::util::check_strided_shape_2d(values_vec_.n_row(), values_vec_.n_col(), "the 2D shared agas");
    dim_c_x_ = values_vec_.n_row();
    dim_c_y_ = values_vec_.n_col() / 2;
    // ny / 2 + 1 must match the complex values of a row; an odd ny must be passed: its rows (2 * (ny / 2 + 1)
    // doubles) are as long as those of ny - 1, which is derived without it
    dim_r_y_ = hpxfft::util::real_length(dim_c_y_, ny, "ny");
    transposing_ = hpxfft::util::use_transposes(strategy, dim_c_x_);
    fft_c2c_columns_ = hpxfft::util::strided_columns();
    if (transposing_)
    {
        // resize transposed data structure
        trans_values_vec_ = std::move(vector_2d(dim_c_y_, 2 * dim_c_x_, vector_2d::uninitialized));
        // create FFTW plans
        // r2c in y-direction
        fft_r2c_adapter_ = hpxfft::util::fftw_adapter::r2c_1d();
        // (planning with measure overwrites the array: one row of the input shape as scratch)
        vector_2d r2c_scratch(1, 2 * dim_c_y_, vector_2d::uninitialized);
        fft_r2c_adapter_.plan(
            dim_r_y_, PLAN_FLAG, r2c_scratch.row(0), reinterpret_cast<fftw_complex *>(r2c_scratch.row(0)));
        // c2c in x-direction
        fft_c2c_adapter_ = hpxfft::util::fftw_adapter::c2c_1d();
        fft_c2c_adapter_.plan(dim_c_x_,
                              PLAN_FLAG,
                              reinterpret_cast<fftw_complex *>(trans_values_vec_.row(0)),
                              reinterpret_cast<fftw_complex *>(trans_values_vec_.row(0)),
                              hpxfft::util::fftw_adapter::direction::forward);
    }
    else
    {
        // FFTW planning with measure or higher overwrites the arrays it plans with, so the plans are made on a
        // scratch array of the same shape (the plans can be executed on any array with this layout and alignment)
        trans_values_vec_ = vector_2d();
        vector_2d scratch(dim_c_x_, 2 * dim_c_y_, vector_2d::uninitialized);
        auto *scratch_c = reinterpret_cast<fftw_complex *>(scratch.row(0));
        fft_r2c_adapter_ = hpxfft::util::fftw_adapter::r2c_1d();
        fft_r2c_adapter_.plan(dim_r_y_, PLAN_FLAG, scratch.row(0), scratch_c);
        fft_c2c_columns_.plan(dim_c_x_, dim_c_y_, PLAN_FLAG, scratch_c);
    }
    // resize futures
    r2c_futures_.resize(dim_c_x_);
    if (transposing_)
    {
        trans_y_to_x_futures_.resize(hpxfft::util::transpose_tiles(dim_c_y_));
        c2c_futures_.resize(hpxfft::util::transpose_tiles(dim_c_y_));
        trans_x_to_y_futures_.resize(hpxfft::util::transpose_tiles(dim_c_y_));
    }
    else
    {
        c2c_futures_.resize(fft_c2c_columns_.blocks());
    }
    // allow one transform
    ready_ = true;
}
