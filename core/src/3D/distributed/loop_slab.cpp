#include "../../../include/hpxfft/3D/distributed/loop.hpp"
#include "../../../include/hpxfft/util/comm_basename.hpp"
#include "../../../include/hpxfft/util/real_length.hpp"
#include "../../../include/hpxfft/util/transpose.hpp"
#include <algorithm>
#include <hpx/runtime_distributed.hpp>  // for hpx::get_locality_id, hpx::get_num_localities

void hpxfft::fft3D::distributed::loop::slab::initialize(
    vector_3d values_vec, const std::string COMM_FLAG, const std::string PLAN_FLAG, const std::size_t nz)
{
    // reject an unsupported run flag before any collective operation
    // a failed initialize leaves the object without a transform to run
    ready_ = false;
    initialized_ = false;
    check_comm_flag(COMM_FLAG, "the slab decomposition");
    // unique communicator names of this object (taken at the same point on every locality)
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/slab/");
    this_locality_ = hpx::get_locality_id();
    // move data into own structure
    values_vec_ = std::move(values_vec);
    // the global size is derived from the local block: all blocks must have the same shape
    hpxfft::util::check_equal_local_shape({ values_vec_.n_x(), values_vec_.n_y(), values_vec_.n_z() });
    // locality information
    num_localities_ = hpx::get_num_localities(hpx::launch::sync);
    // parameters
    n_x_local_ = values_vec_.n_x();
    // y is split into blocks of n_y / L elements; the first n_y % L localities hold one more
    y_offsets_ = hpxfft::util::block_offsets(values_vec_.n_y(), num_localities_);
    n_y_local_ = y_offsets_[this_locality_ + 1] - y_offsets_[this_locality_];
    n_z_local_ = values_vec_.n_z() / (2 * num_localities_);
    dim_c_y_ = values_vec_.n_y();
    dim_c_z_ = values_vec_.n_z() / 2;
    dim_r_z_ = hpxfft::util::real_length(dim_c_z_, nz, "nz");
    dim_c_x_ = n_x_local_ * num_localities_;
    dim_c_z_part_ = 2 * dim_c_z_ / num_localities_;
    dim_c_y_part_ = 2 * dim_c_y_ / num_localities_;
    dim_c_x_part_ = 2 * dim_c_x_ / num_localities_;

    // z is never distributed in the slab decomposition; y only has to provide at least one row per locality
    if (values_vec_.n_y() < num_localities_)
    {
        throw std::invalid_argument("Dimension y of the 3D Matrix is smaller than the number of localities");
    }

    // resize other data structures
    permuted_vec_ = std::move(vector_3d(n_x_local_, dim_c_z_, 2 * dim_c_y_, vector_3d::uninitialized));
    // the buffers of the exchange back to the original layout are only needed without transposed output
    transposed_out_at_initialize_ = transposed_out_;
    values_prep_.resize(num_localities_);
    permuted_values_prep_.resize(num_localities_);
    for (std::size_t i = 0; i < num_localities_; ++i)
    {
        permuted_values_prep_[i] =
            vector_3d(n_x_local_, dim_c_z_, 2 * (y_offsets_[i + 1] - y_offsets_[i]), vector_3d::uninitialized);
        if (!transposed_out_)
        {
            values_prep_[i] = vector_3d(n_y_local_, dim_c_z_, 2 * n_x_local_, vector_3d::uninitialized);
        }
    }
    // create FFTW plans
    // r2c in z-direction
    fftw_r2c_adapter_dir_z_ = hpxfft::util::fftw_adapter::r2c_1d();
    fftw_r2c_adapter_dir_z_.plan(
        dim_r_z_, PLAN_FLAG, permuted_vec_.slice_yz(0), reinterpret_cast<fftw_complex *>(permuted_vec_.slice_yz(0)));
    // c2c in y-direction
    fftw_c2c_adapter_dir_y_ = hpxfft::util::fftw_adapter::c2c_1d();
    fftw_c2c_adapter_dir_y_.plan(
        dim_c_y_,
        PLAN_FLAG,
        reinterpret_cast<fftw_complex *>(permuted_vec_.slice_yz(0)),
        reinterpret_cast<fftw_complex *>(permuted_vec_.slice_yz(0)),
        hpxfft::util::fftw_adapter::direction::forward);
    // c2c in x-direction
    fftw_c2c_adapter_dir_x_ = hpxfft::util::fftw_adapter::c2c_1d();
    fftw_c2c_adapter_dir_x_.plan(
        dim_c_x_,
        PLAN_FLAG,
        reinterpret_cast<fftw_complex *>(permuted_vec_.slice_yz(0)),
        reinterpret_cast<fftw_complex *>(permuted_vec_.slice_yz(0)),
        hpxfft::util::fftw_adapter::direction::forward);
    // communication specific initialization
    parse_comm_flag(COMM_FLAG, num_localities_);
    if (COMM_FLAG_ == "scatter")
    {
        communication_vec_.resize(num_localities_);
        communication_futures_.resize(num_localities_);
        // setup communicators
        basename_storage_.resize(num_localities_);
        if (hierarchical_scatter_)
        {
            // communicator i is rooted at locality i; below the flat fallback threshold each of them is a single
            // flat communicator
            hierarchical_scatter_communicators_.resize(num_localities_);
            for (std::size_t i = 0; i < num_localities_; ++i)
            {
                basename_storage_[i] = basename_prefix + std::to_string(i);
                hierarchical_scatter_communicators_[i].emplace(hpx::collectives::create_hierarchical_communicator(
                    basename_storage_[i].c_str(),
                    hpx::collectives::num_sites_arg(num_localities_),
                    hpx::collectives::this_site_arg(this_locality_),
                    hpx::collectives::arity_arg(hierarchical_arity_),
                    hpx::collectives::generation_arg(),
                    hpx::collectives::root_site_arg(i),
                    hpx::collectives::flat_fallback_threshold_arg(hierarchical_flat_threshold_)));
            }
            // allow one transform
            ready_ = true;
            initialized_ = true;
            return;
        }
        communicators_.resize(num_localities_);
        for (std::size_t i = 0; i < num_localities_; ++i)
        {
            basename_storage_[i] = basename_prefix + std::to_string(i);
            // Host the communicator on the locality that scatters through it
            // (root_site = i); with the default root site (0) every scatter
            // is staged on locality 0 first.
            communicators_[i] = std::move(hpx::collectives::create_communicator(
                basename_storage_[i].c_str(),
                hpx::collectives::num_sites_arg(num_localities_),
                hpx::collectives::this_site_arg(this_locality_),
                hpx::collectives::generation_arg(),
                hpx::collectives::root_site_arg(i)));
        }
        // The communicators are futures: scatter_to/scatter_from read num_sites from the communicator's info, which
        // is only attached once it has been created/found. Wait for all of them before use.
        for (auto &communicator : communicators_)
        {
            communicator.wait();
        }
    }
    else if (COMM_FLAG_ == "all_to_all")
    {
        communication_vec_.resize(1);
        // setup communicators
        basename_storage_.resize(1);
        communicators_.resize(1);
        basename_storage_[0] = basename_prefix + "0";
        if (routed_)
        {
            communicators_[0] = std::move(hpx::collectives::create_communicator(
                basename_storage_[0].c_str(),
                hpx::collectives::num_sites_arg(num_localities_),
                hpx::collectives::this_site_arg(this_locality_)));
        }
    }
    else
    {
        // unreachable: the flag was checked at the start of initialize
        throw std::logic_error("Unsupported communication flag " + COMM_FLAG);
    }
    // allow one transform
    ready_ = true;
    initialized_ = true;
}

// scatter communitcation (flat or hierarchical communicators): the locality `root` sends one block to every locality
hpx::future<hpxfft::fft3D::distributed::vector_3d> hpxfft::fft3D::distributed::loop::slab::scatter_exchange(
    const std::size_t root, std::vector<vector_3d> &&prep, std::size_t generation)
{
    if (hierarchical_scatter_)
    {
        auto &communicator = *hierarchical_scatter_communicators_[root];
        if (this_locality_ != root)
        {
            // receive from the root
            return hpx::collectives::scatter_from<vector_3d>(
                communicator,
                hpx::collectives::this_site_arg(this_locality_),
                hpx::collectives::generation_arg(generation));
        }
        // send from this locality (the root of the communicator)
        return hpx::collectives::scatter_to(
            communicator,
            std::move(prep),
            hpx::collectives::this_site_arg(this_locality_),
            hpx::collectives::generation_arg(generation));
    }
    if (this_locality_ != root)
    {
        // receive from other locality
        return hpx::collectives::scatter_from<vector_3d>(
            communicators_[root], hpx::collectives::generation_arg(generation));
    }
    // send from this locality
    return hpx::collectives::scatter_to(
        communicators_[root], std::move(prep), hpx::collectives::generation_arg(generation));
}

void hpxfft::fft3D::distributed::loop::slab::communicate_scatter_vec(const std::size_t i)
{
    communication_futures_[i] = scatter_exchange(i, std::move(values_prep_), 2);
}

void hpxfft::fft3D::distributed::loop::slab::communicate_scatter_permuted_vec(const std::size_t i)
{
    communication_futures_[i] = scatter_exchange(i, std::move(permuted_values_prep_), 1);
}

// all to all communication: direct exchange between the localities, or (reference) routed through a root site
hpx::future<std::vector<hpxfft::fft3D::distributed::vector_3d>>
hpxfft::fft3D::distributed::loop::slab::all_to_all_exchange(std::vector<vector_3d> &&prep, std::size_t generation)
{
    if (routed_)
    {
        return hpx::collectives::all_to_all(
            communicators_[0], std::move(prep), hpx::collectives::generation_arg(generation));
    }
    // all_to_all by name with a threshold of 0 selects the direct exchange also for rows of dynamic size; it needs an
    // explicit generation and at least three sites (otherwise HPX routes the data)
    return hpx::collectives::all_to_all(
        basename_storage_[0].c_str(),
        std::move(prep),
        hpx::collectives::num_sites_arg(num_localities_),
        hpx::collectives::this_site_arg(this_locality_),
        hpx::collectives::generation_arg(generation),
        hpx::collectives::root_site_arg(0),
        hpx::collectives::pairwise_threshold_arg(0));
}

void hpxfft::fft3D::distributed::loop::slab::communicate_all_to_all_vec()
{
    communication_vec_ = all_to_all_exchange(std::move(values_prep_), 2).get();
}

void hpxfft::fft3D::distributed::loop::slab::communicate_all_to_all_permuted_vec()
{
    communication_vec_ = all_to_all_exchange(std::move(permuted_values_prep_), 1).get();
}

// permute data for FFT in y-direction (only local data)
void hpxfft::fft3D::distributed::loop::slab::permute_distributed_x_z_y(const std::size_t slice_x,
                                                                       const std::size_t /*i*/)
{
    // transpose of the (y, z) matrix of complex numbers of the slice
    hpxfft::util::transpose_complex(
        values_vec_.slice_yz(slice_x),
        values_vec_.n_z(),
        permuted_vec_.slice_yz(slice_x),
        permuted_vec_.n_z(),
        values_vec_.n_y(),
        values_vec_.n_z() / 2);
}

// permute data after communication
void hpxfft::fft3D::distributed::loop::slab::permute_distributed_z_y_x(const std::size_t slice_y, const std::size_t i)
{
    const std::size_t offset = (values_vec_.n_z() / num_localities_) * i;
    const vector_3d &comm = communication_vec_[i];
    // rows: x of the source locality, columns: local y
    hpxfft::util::transpose_complex(
        comm.data() + slice_y * comm.n_z(),
        comm.n_y() * comm.n_z(),
        values_vec_.data() + slice_y * values_vec_.n_z() + offset,
        values_vec_.n_y() * values_vec_.n_z(),
        values_vec_.n_z() / num_localities_ / 2,
        values_vec_.n_x());
}

void hpxfft::fft3D::distributed::loop::slab::permute_distributed_z_x_y(const std::size_t slice_x, const std::size_t i)
{
    const vector_3d &comm = communication_vec_[i];
    // rows: z (complex), columns: x
    hpxfft::util::transpose_complex(
        comm.data() + slice_x * comm.n_y() * comm.n_z(),
        comm.n_z(),
        permuted_vec_.data() + (y_offsets_[i] + slice_x) * permuted_vec_.n_z(),
        permuted_vec_.n_y() * permuted_vec_.n_z(),
        permuted_vec_.n_z() / 2,
        permuted_vec_.n_x());
}

void hpxfft::fft3D::distributed::loop::slab::split_vec(const std::size_t x)
{
    const std::size_t part = values_vec_.n_z() / num_localities_;
    for (std::size_t j = 0; j < num_localities_; j++)
    {
        for (std::size_t y = 0; y < values_prep_[j].n_y(); ++y)
        {
            // contiguous run in z: plain copy
            std::copy_n(&values_vec_(x, y, part * j), part, &values_prep_[j](x, y, 0));
        }
    }
}

void hpxfft::fft3D::distributed::loop::slab::split_permuted_vec(const std::size_t x)
{
    for (std::size_t j = 0; j < num_localities_; j++)
    {
        const std::size_t part = 2 * (y_offsets_[j + 1] - y_offsets_[j]);
        for (std::size_t y = 0; y < permuted_vec_.n_y(); ++y)
        {
            std::copy_n(&permuted_vec_(x, y, 2 * y_offsets_[j]), part, &permuted_values_prep_[j](x, y, 0));
        }
    }
}

// 3D FFT algorithm
hpxfft::fft3D::distributed::vector_3d hpxfft::fft3D::distributed::loop::slab::fft_3d_r2c()
{
    check_transposed_output_unchanged();
    begin_transform("fft_3d_r2c");
    /////////////////////////////////////////////////////////////////
    // first dimension
    auto start_total = t_.now();
    // first loop over x
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        n_x_local_,
        [&](auto i)
        {
            // second loop over y
            for (std::size_t j = 0; j < dim_c_y_; j++)
            {
                // fft for z direction
                fft_1d_r2c_inplace(i, j);
            }
        });
    // first permute and second fft can all happen locally
    auto start_first_permute = t_.now();
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        n_x_local_,
        [&](auto i)
        {
            // permute second and third dimension x-y-z -> x-z-y
            permute_distributed_x_z_y(i, 0);
        });
    // dimesions are now x z y
    auto start_second_fft = t_.now();
    // first loop over x
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        n_x_local_,
        [&](auto i)
        {
            // second loop over z
            for (std::size_t j = 0; j < dim_c_z_; j++)
            {
                // fft for y direction
                fft_1d_c2c_y_inplace(i, j);
            }
            // rearrange the slice for the communication step (split along the third dimension, y) while it is still
            // in cache (fused with the FFTs)
            split_permuted_vec(i);
        });
    // the split is part of the FFT task: first_split is 0
    auto start_first_split = t_.now();
    // communication for FFT in third dimension
    auto start_first_comm = t_.now();
    if (COMM_FLAG_ == "scatter")
    {
        for (std::size_t i = 0; i < num_localities_; ++i)
        {
            // scatter operation from all localities
            communicate_scatter_permuted_vec(i);
        }
        // global sychronization
        if (scatter_sync_)
        {
            for (std::size_t i = 0; i < num_localities_; ++i)
            {
                communication_vec_[i] = communication_futures_[i].get();
            }
        }
    }
    else if (COMM_FLAG_ == "all_to_all")
    {
        // all to all operation
        // (implicit) global sychronization
        communicate_all_to_all_permuted_vec();
    }
    else
    {
        throw std::logic_error("Communication scheme not specified during initialization");
    }
    auto start_second_permute = t_.now();
    // the received y rows replace the input: reuse its buffer when the size is the same, otherwise allocate
    if (n_y_local_ * dim_c_z_ * 2 * dim_c_x_ == values_vec_.n_x() * values_vec_.n_y() * values_vec_.n_z())
    {
        values_vec_.rearrange(n_y_local_, dim_c_z_, 2 * dim_c_x_);
    }
    else
    {
        values_vec_ = vector_3d(n_y_local_, dim_c_z_, 2 * dim_c_x_, vector_3d::uninitialized);
    }
    // for every locality
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        num_localities_,
        [&](auto i)
        {
            if (!scatter_sync_)
            {
                communication_vec_[i] = communication_futures_[i].get();
            }
            // for every "slice" in the second dimension (z)
            hpx::experimental::for_loop(
                hpx::execution::par,
                0,
                dim_c_z_,
                [&](auto k)
                {
                    // permute first and third dimension x-z-y -> y-z-x
                    permute_distributed_z_y_x(k, i);
                });
        });
    // third fft
    auto start_third_fft = t_.now();
    // for every (local) y
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        n_y_local_,
        [&](auto i)
        {
            // for every z
            for (std::size_t j = 0; j < dim_c_z_; ++j)
            {
                // 1D FFT c2c in x-direction
                fft_1d_c2c_x_inplace(i, j);
            }
            if (!transposed_out_)
            {
                // rearrange the slice for the final communication step while it is still in cache (fused with the
                // FFTs)
                split_vec(i);
            }
        });
    // the split is part of the FFT task: second_split is 0
    auto start_second_split = t_.now();
    if (transposed_out_)
    {
        // result stays in y-z-x layout (y distributed): no final transpose
        auto stop_total = t_.now();
        measurements_["total"] = stop_total - start_total;
        measurements_["first_fftw"] = start_first_permute - start_total;
        measurements_["first_permute"] = start_second_fft - start_first_permute;
        measurements_["second_fftw"] = start_first_split - start_second_fft;
        measurements_["first_split"] = start_first_comm - start_first_split;
        measurements_["first_comm"] = start_second_permute - start_first_comm;
        measurements_["second_permute"] = start_third_fft - start_second_permute;
        measurements_["third_fftw"] = start_second_split - start_third_fft;
        measurements_["second_split"] = 0.0;
        measurements_["second_comm"] = 0.0;
        measurements_["third_permute"] = 0.0;
        return std::move(values_vec_);
    }
    // communication to get original data layout
    auto start_second_comm = t_.now();
    if (COMM_FLAG_ == "scatter")
    {
        for (std::size_t i = 0; i < num_localities_; ++i)
        {
            // scatter operation from all localities
            communicate_scatter_vec(i);
        }
        // global synchronization
        if (scatter_sync_)
        {
            for (std::size_t i = 0; i < num_localities_; ++i)
            {
                communication_vec_[i] = communication_futures_[i].get();
            }
        }
    }
    else if (COMM_FLAG_ == "all_to_all")
    {
        // all to all operation
        // (implicit) global sychronization
        communicate_all_to_all_vec();
    }
    permuted_vec_.rearrange(n_x_local_, dim_c_y_, 2 * dim_c_z_);
    auto start_third_permute = t_.now();
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        num_localities_,
        [&](auto i)
        {
            if (!scatter_sync_)
            {
                communication_vec_[i] = communication_futures_[i].get();
            }
            hpx::experimental::for_loop(
                hpx::execution::par,
                0,
                communication_vec_[i].n_x(),  // y rows of locality i
                [&](auto j)
                {
                    // permute whole matrix y-z-x -> x-y-z
                    permute_distributed_z_x_y(j, i);
                });
        });
    auto stop_total = t_.now();

    ////////////////////////////////////////////////////////////////
    // additional runtimes
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_first_permute - start_total;
    measurements_["first_permute"] = start_second_fft - start_first_permute;
    measurements_["second_fftw"] = start_first_split - start_second_fft;
    measurements_["first_split"] = start_first_comm - start_first_split;
    measurements_["first_comm"] = start_second_permute - start_first_comm;
    measurements_["second_permute"] = start_third_fft - start_second_permute;
    measurements_["third_fftw"] = start_second_split - start_third_fft;
    measurements_["second_split"] = start_second_comm - start_second_split;
    measurements_["second_comm"] = start_third_permute - start_second_comm;
    measurements_["third_permute"] = stop_total - start_third_permute;

    ////////////////////////////////////////////////////////////////
    return std::move(permuted_vec_);
}
