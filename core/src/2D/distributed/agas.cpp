#include "../../../include/hpxfft/2D/distributed/agas.hpp"

#include "../../../include/hpxfft/util/comm_basename.hpp"
#include "../../../include/hpxfft/util/comm_flag.hpp"
#include "../../../include/hpxfft/util/transform_guard.hpp"
#include <hpx/hpx_init.hpp>
#include <hpx/modules/components.hpp>

// HPX_REGISTER_COMPONENT() exposes the component creation
// through hpx::new_<>().
typedef hpx::components::component<hpxfft::fft2D::distributed::agas_server> distributed_agas_server_type;
HPX_REGISTER_COMPONENT(distributed_agas_server_type, hpxfft_fft2D_distributed_agas_server)

// HPX_REGISTER_ACTION() exposes the component member function for remote
// invocation.
HPX_REGISTER_ACTION(hpxfft::fft2D::distributed::agas_server::fft_2d_r2c_action,
                    hpxfft_fft2D_distributed_agas_fft_2d_r2c_action)

HPX_REGISTER_ACTION(hpxfft::fft2D::distributed::agas_server::initialize_action,
                    hpxfft_fft2D_distributed_agas_initialize_action)

// FFT backend
void hpxfft::fft2D::distributed::agas_server::fft_1d_r2c_inplace(const std::size_t i)
{
    fft_r2c_adapter_.execute(values_vec_.row(i), reinterpret_cast<fftw_complex *>(values_vec_.row(i)));
}

void hpxfft::fft2D::distributed::agas_server::fft_1d_c2c_inplace(const std::size_t i)
{
    fft_c2c_adapter_.execute(reinterpret_cast<fftw_complex *>(trans_values_vec_.row(i)),
                             reinterpret_cast<fftw_complex *>(trans_values_vec_.row(i)));
}

// split data for communication
void hpxfft::fft2D::distributed::agas_server::split_vec(const std::size_t i)
{
    for (std::size_t j = 0; j < num_localities_; ++j)
    {  // std::move same performance
        std::copy(values_vec_.row(i) + j * dim_c_y_part_,
                  values_vec_.row(i) + (j + 1) * dim_c_y_part_,
                  values_prep_[j].begin() + i * dim_c_y_part_);
    }
}

void hpxfft::fft2D::distributed::agas_server::split_trans_vec(const std::size_t i)
{
    for (std::size_t j = 0; j < num_localities_; ++j)
    {  // std::move same performance
        std::copy(trans_values_vec_.row(i) + j * dim_c_x_part_,
                  trans_values_vec_.row(i) + (j + 1) * dim_c_x_part_,
                  trans_values_prep_[j].begin() + i * dim_c_x_part_);
    }
}

// scatter communication
void hpxfft::fft2D::distributed::agas_server::communicate_scatter_vec(const std::size_t i)
{
    if (this_locality_ != i)
    {
        // receive from other locality
        communication_vec_[i] =
            hpx::collectives::scatter_from<std::vector<real>>(communicators_[i], hpx::collectives::generation_arg(1))
                .get();
    }
    else
    {
        // send from this locality
        communication_vec_[i] = hpx::collectives::scatter_to(
                                    communicators_[i], std::move(values_prep_), hpx::collectives::generation_arg(1))
                                    .get();
    }
}

void hpxfft::fft2D::distributed::agas_server::communicate_scatter_trans_vec(const std::size_t i)
{
    if (this_locality_ != i)
    {
        // receive from other locality
        communication_vec_[i] =
            hpx::collectives::scatter_from<std::vector<real>>(communicators_[i], hpx::collectives::generation_arg(2))
                .get();
    }
    else
    {
        // send from this locality
        communication_vec_[i] =
            hpx::collectives::scatter_to(
                communicators_[i], std::move(trans_values_prep_), hpx::collectives::generation_arg(2))
                .get();
    }
}

// all to all communication
void hpxfft::fft2D::distributed::agas_server::communicate_all_to_all_vec()
{
    communication_vec_ =
        hpx::collectives::all_to_all(communicators_[0], std::move(values_prep_), hpx::collectives::generation_arg(1))
            .get();
}

void hpxfft::fft2D::distributed::agas_server::communicate_all_to_all_trans_vec()
{
    communication_vec_ = hpx::collectives::all_to_all(
                             communicators_[0], std::move(trans_values_prep_), hpx::collectives::generation_arg(2))
                             .get();
}

// transpose after communication
void hpxfft::fft2D::distributed::agas_server::transpose_y_to_x(const std::size_t k, const std::size_t i)
{
    std::size_t index_in;
    std::size_t index_out;
    const std::size_t offset_in = 2 * k;
    // the rows (x) of locality i form the block starting at x = i * dim_input
    const std::size_t factor_in = dim_c_y_part_;
    const std::size_t dim_input = communication_vec_[i].size() / factor_in;
    const std::size_t offset_out = 2 * i * dim_input;

    for (std::size_t j = 0; j < dim_input; ++j)
    {
        // compute indices once use twice
        index_in = factor_in * j + offset_in;
        index_out = 2 * j + offset_out;
        // transpose
        trans_values_vec_(k, index_out) = communication_vec_[i][index_in];
        trans_values_vec_(k, index_out + 1) = communication_vec_[i][index_in + 1];
    }
}

void hpxfft::fft2D::distributed::agas_server::transpose_x_to_y(const std::size_t j, const std::size_t i)
{
    std::size_t index_in;
    std::size_t index_out;
    // the rows (y) of locality i form the block starting at y = i * n_y_local_
    const std::size_t offset_out = 2 * i * n_y_local_;
    const std::size_t factor_in = dim_c_x_part_;
    const std::size_t dim_input = communication_vec_[i].size() / dim_c_y_part_;

    for (std::size_t k = 0; k < dim_input; ++k)
    {
        // compute indices once use twice
        std::size_t offset_in = 2 * k;
        index_in = factor_in * j + offset_in;
        index_out = 2 * j + offset_out;
        // transpose
        values_vec_(k, index_out) = communication_vec_[i][index_in];
        values_vec_(k, index_out + 1) = communication_vec_[i][index_in + 1];
    }
}

// 2D FFT algorithm
hpxfft::fft2D::distributed::vector_2d hpxfft::fft2D::distributed::agas_server::fft_2d_r2c()
{
    // initialize + one transform per object: the transform moves the data and buffers out of the object
    hpxfft::util::begin_transform(ready_, "fft_2d_r2c of the 2D agas class");
    // first dimension
    for (std::size_t i = 0; i < n_x_local_; ++i)
    {
        // 1d FFT r2c in y-direction
        r2c_futures_[i] = hpx::async(fft_1d_r2c_inplace_action(), get_id(), i);
        // prepare for communication
        split_vec_futures_[i] = r2c_futures_[i].then(
            hpx::launch::sync,
            [=, this](hpx::future<void> r)
            {
                r.get();
                return hpx::async(split_vec_action(), get_id(), i);
            });
    }
    // local synchronization step for communication
    hpx::shared_future<vector_future> all_split_vec_futures = hpx::when_all(split_vec_futures_);
    // communication for FFT in second dimension
    if (COMM_FLAG_ == "scatter")
    {
        // scatter operation from all localities
        for (std::size_t i = 0; i < num_localities_; ++i)
        {
            communication_futures_[i] = all_split_vec_futures.then(
                hpx::launch::sync,
                [=, this](hpx::shared_future<vector_future> r)
                {
                    r.get();
                    return hpx::async(communicate_scatter_vec_action(), get_id(), i);
                });
        }
        // tranpose from y-direction to x-direction
        for (std::size_t k = 0; k < n_y_local_; ++k)
        {
            for (std::size_t i = 0; i < num_localities_; ++i)
            {
                trans_y_to_x_futures_[k][i] = communication_futures_[i].then(
                    hpx::launch::sync,
                    [=, this](hpx::shared_future<void> r)
                    {
                        r.get();
                        return hpx::async(transpose_y_to_x_action(), get_id(), k, i);
                    });
            }
        }
    }
    else if (COMM_FLAG_ == "all_to_all")
    {
        // all to all operation
        communication_futures_[0] = all_split_vec_futures.then(
            hpx::launch::sync,
            [=, this](hpx::shared_future<vector_future> r)
            {
                r.get();
                return hpx::async(communicate_all_to_all_vec_action(), get_id());
            });
        // tranpose from y-direction to x-direction
        for (std::size_t k = 0; k < n_y_local_; ++k)
        {
            for (std::size_t i = 0; i < num_localities_; ++i)
            {
                trans_y_to_x_futures_[k][i] = communication_futures_[0].then(
                    hpx::launch::sync,
                    [=, this](hpx::shared_future<void> r)
                    {
                        r.get();
                        return hpx::async(transpose_y_to_x_action(), get_id(), k, i);
                    });
            }
        }
    }
    else
    {
        throw std::logic_error("Communication scheme not specified during initialization");
    }
    // second dimension
    for (std::size_t i = 0; i < n_y_local_; ++i)
    {
        // synchronize
        hpx::future<vector_future> all_trans_y_to_x_i_futures = hpx::when_all(trans_y_to_x_futures_[i]);
        // 1D FFT in x-direction
        c2c_futures_[i] = all_trans_y_to_x_i_futures.then(
            hpx::launch::sync,
            [=, this](hpx::future<vector_future> r)
            {
                r.get();
                return hpx::async(fft_1d_c2c_inplace_action(), get_id(), i);
            });
        // prepare for communication
        split_trans_vec_futures_[i] = c2c_futures_[i].then(
            hpx::launch::sync,
            [=, this](hpx::future<void> r)
            {
                r.get();
                return hpx::async(split_trans_vec_action(), get_id(), i);
            });
    }
    // local synchronization step for communication
    hpx::shared_future<vector_future> all_split_trans_vec_futures = hpx::when_all(split_trans_vec_futures_);
    /////////////////////////////////
    // communication to get original data layout
    if (COMM_FLAG_ == "scatter")
    {
        // scatter operation from all localities
        for (std::size_t i = 0; i < num_localities_; ++i)
        {
            communication_futures_[i] = all_split_trans_vec_futures.then(
                hpx::launch::sync,
                [=, this](hpx::shared_future<vector_future> r)
                {
                    r.get();
                    return hpx::async(communicate_scatter_trans_vec_action(), get_id(), i);
                });
        }
        // tranpose from x-direction to y-direction
        for (std::size_t j = 0; j < n_y_local_; ++j)
        {
            for (std::size_t i = 0; i < num_localities_; ++i)
            {
                trans_x_to_y_futures_[j][i] = communication_futures_[i].then(
                    hpx::launch::sync,
                    [=, this](hpx::shared_future<void> r)
                    {
                        r.get();
                        return hpx::async(transpose_x_to_y_action(), get_id(), j, i);
                    });
            }
        }
    }
    else if (COMM_FLAG_ == "all_to_all")
    {
        // all to all operation
        communication_futures_[0] = all_split_trans_vec_futures.then(
            hpx::launch::sync,
            [=, this](hpx::shared_future<vector_future> r)
            {
                r.get();
                return hpx::async(communicate_all_to_all_trans_vec_action(), get_id());
            });
        // tranpose from x-direction to y-direction
        for (std::size_t k = 0; k < n_y_local_; ++k)
        {
            for (std::size_t i = 0; i < num_localities_; ++i)
            {
                trans_x_to_y_futures_[k][i] = communication_futures_[0].then(
                    hpx::launch::sync,
                    [=, this](hpx::shared_future<void> r)
                    {
                        r.get();
                        return hpx::async(transpose_x_to_y_action(), get_id(), k, i);
                    });
            }
        }
    }
    // wait for every task to finish
    for (std::size_t i = 0; i < n_x_local_; ++i)
    {
        hpx::wait_all(trans_x_to_y_futures_[i]);
    };
    return std::move(values_vec_);
}

// initialization
void hpxfft::fft2D::distributed::agas_server::initialize(
    hpxfft::fft2D::distributed::vector_2d values_vec, const std::string COMM_FLAG, const std::string PLAN_FLAG)
{
    // a failed initialize leaves the object without a transform to run
    ready_ = false;
    // reject an unsupported run flag before any collective operation (the flag is the same on all localities)
    hpxfft::util::check_comm_flag(COMM_FLAG, { "scatter", "all_to_all" }, "the 2D agas class");
    // unique communicator names of this object (taken at the same point on every locality)
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/agas2d/");
    // move data into own structure
    values_vec_ = std::move(values_vec);
    // locality information
    this_locality_ = hpx::get_locality_id();
    num_localities_ = hpx::get_num_localities(hpx::launch::sync);
    // parameters
    n_x_local_ = values_vec_.n_row();
    dim_c_x_ = n_x_local_ * num_localities_;
    dim_c_y_ = values_vec_.n_col() / 2;
    dim_r_y_ = 2 * dim_c_y_ - 2;
    if (dim_c_y_ % num_localities_ != 0)
    {
        throw std::invalid_argument(
            "Number of complex values in y (ny / 2 + 1) must be divisible by the number of localities");
    }
    n_y_local_ = dim_c_y_ / num_localities_;
    dim_c_y_part_ = 2 * dim_c_y_ / num_localities_;
    dim_c_x_part_ = 2 * dim_c_x_ / num_localities_;
    // resize other data structures
    trans_values_vec_ = std::move(vector_2d(n_y_local_, 2 * dim_c_x_, vector_2d::uninitialized));
    values_prep_.resize(num_localities_);
    trans_values_prep_.resize(num_localities_);
    for (std::size_t i = 0; i < num_localities_; ++i)
    {
        values_prep_[i].resize(n_x_local_ * dim_c_y_part_);
        trans_values_prep_[i].resize(n_y_local_ * dim_c_x_part_);
    }
    // create FFTW plans
    // r2c in y-direction
    fft_r2c_adapter_ = hpxfft::util::fftw_adapter::r2c_1d();
    fft_r2c_adapter_.plan(
        dim_r_y_, PLAN_FLAG, trans_values_vec_.row(0), reinterpret_cast<fftw_complex *>(trans_values_vec_.row(0)));
    // c2c in x-direction
    fft_c2c_adapter_ = hpxfft::util::fftw_adapter::c2c_1d();
    fft_c2c_adapter_.plan(dim_c_x_,
                          PLAN_FLAG,
                          reinterpret_cast<fftw_complex *>(trans_values_vec_.row(0)),
                          reinterpret_cast<fftw_complex *>(trans_values_vec_.row(0)),
                          hpxfft::util::fftw_adapter::direction::forward);
    // communication specific initialization
    COMM_FLAG_ = COMM_FLAG;
    if (COMM_FLAG_ == "scatter")
    {
        communication_vec_.resize(num_localities_);
        communication_futures_.resize(num_localities_);
        // setup communicators
        basename_storage_.resize(num_localities_);
        communicators_.resize(num_localities_);
        for (std::size_t i = 0; i < num_localities_; ++i)
        {
            basename_storage_[i] = basename_prefix + std::to_string(i);
            // Host the communicator on the locality that scatters through it
            // (root_site = i). With the default root site (0) every scatter is
            // staged on locality 0 first: the data crosses the network twice
            // and locality 0 becomes a hub for all of them.
            communicators_[i] = std::move(hpx::collectives::create_communicator(
                basename_storage_[i].c_str(),
                hpx::collectives::num_sites_arg(num_localities_),
                hpx::collectives::this_site_arg(this_locality_),
                hpx::collectives::generation_arg(),
                hpx::collectives::root_site_arg(i)));
        }
        // The communicators are futures: on HPX master, scatter_to/scatter_from read num_sites from the
        // communicator's info, which is only attached once the communicator has been created/found. Make sure all
        // communicators are ready before they are used (otherwise num_sites is unset and scatter_to fails with
        // "the number of values to scatter must be equal to the number of participating sites").
        for (auto &communicator : communicators_)
        {
            communicator.wait();
        }
    }
    else if (COMM_FLAG_ == "all_to_all")
    {
        communication_vec_.resize(1);
        communication_futures_.resize(1);
        // setup communicators
        basename_storage_.resize(1);
        communicators_.resize(1);
        basename_storage_[0] = basename_prefix + "0";
        communicators_[0] = std::move(hpx::collectives::create_communicator(
            basename_storage_[0].c_str(),
            hpx::collectives::num_sites_arg(num_localities_),
            hpx::collectives::this_site_arg(this_locality_)));
    }
    else
    {
        // unreachable: the flag was checked at the start of initialize
        throw std::logic_error("Unsupported communication flag " + COMM_FLAG);
    }
    // resize futures
    r2c_futures_.resize(n_x_local_);
    split_vec_futures_.resize(n_x_local_);
    c2c_futures_.resize(n_y_local_);
    split_trans_vec_futures_.resize(n_y_local_);
    trans_y_to_x_futures_.resize(n_y_local_);
    trans_x_to_y_futures_.resize(n_x_local_);
    for (std::size_t i = 0; i < n_y_local_; ++i)
    {
        trans_y_to_x_futures_[i].resize(num_localities_);
    }
    for (std::size_t i = 0; i < n_x_local_; ++i)
    {
        trans_x_to_y_futures_[i].resize(num_localities_);
    }
    // allow one transform
    ready_ = true;
}
