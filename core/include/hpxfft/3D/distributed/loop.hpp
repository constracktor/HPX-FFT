#pragma once
#ifndef hpxfft_distributed_loop_3D_H_INCLUDED
#define hpxfft_distributed_loop_3D_H_INCLUDED

#include "../../util/real.hpp"
#include "../../util/vector_3d.hpp"  // for hpxfft::util::vector_3d
#include "distributed_base.hpp"
#include <cmath>
#include <hpx/parallel/algorithms/for_loop.hpp>
#include <optional>

namespace hpxfft::fft3D::distributed::loop
{
using vector_3d = hpxfft::util::vector_3d<real>;

struct slab : public base
{
  public:
    slab() = default;

    void initialize(vector_3d values_vec,
                    const std::string COMM_FLAG,
                    const std::string PLAN_FLAG,
                    const std::size_t nz = 0) override;

    vector_3d fft_3d_r2c() override;

  private:
    // permute
    void permute_distributed_x_z_y(const std::size_t slice_x, const std::size_t i) override;
    void permute_distributed_z_y_x(const std::size_t slice_y, const std::size_t i) override;
    void permute_distributed_z_x_y(const std::size_t slice_x, const std::size_t i);

    // split data for communication
    void split_vec(const std::size_t i);
    void split_permuted_vec(const std::size_t i);

    // scatter communication
    void communicate_scatter_vec(const std::size_t i);
    void communicate_scatter_permuted_vec(const std::size_t i);

    // all to all communication
    void communicate_all_to_all_vec();
    void communicate_all_to_all_permuted_vec();

    hpx::future<std::vector<vector_3d>> all_to_all_exchange(std::vector<vector_3d> &&prep, std::size_t generation);
    // scatter through one hierarchical communicator per root (communicator i is rooted at locality i); needs an HPX
    // whose hierarchical communicators support a root site other than 0
    std::vector<std::optional<hpx::collectives::hierarchical_communicator>> hierarchical_scatter_communicators_;
    hpx::future<vector_3d> scatter_exchange(std::size_t root, std::vector<vector_3d> &&prep, std::size_t generation);
    // block offsets of y: locality i holds the y rows [y_offsets_[i], y_offsets_[i + 1]) after the first exchange
    std::vector<std::size_t> y_offsets_;

  public:
    // y rows held by this locality in the transposed output (set_transposed_output), and the first one; valid after a
    // successful initialize (also after the transform), std::logic_error before
    std::size_t local_y_count() const
    {
        require_initialized("local_y_count of the slab");
        return n_y_local_;
    }

    std::size_t local_y_offset() const
    {
        require_initialized("local_y_offset of the slab");
        return y_offsets_[this_locality_];
    }
};

struct pencil : public base
{
  public:
    pencil() = default;

    void initialize(vector_3d values_vec,
                    const std::string COMM_FLAG,
                    const std::string PLAN_FLAG,
                    const std::size_t nz = 0) override;

    vector_3d fft_3d_r2c() override;

    // z frequencies (complex numbers) held by this locality in the transposed output (set_transposed_output), and the
    // first one. Like the y getters below: valid after a successful initialize (also after the transform),
    // std::logic_error before
    std::size_t local_z_count() const
    {
        require_initialized("local_z_count of the pencil");
        return n_z_local_;
    }

    std::size_t local_z_offset() const
    {
        require_initialized("local_z_offset of the pencil");
        return z_offsets_[pos_dir_y_];
    }

    // y rows held by this locality in the transposed output (y_local, z_local, x), and the first one: the y block of
    // its position in x direction (not the y block of its input)
    std::size_t local_y_count() const
    {
        require_initialized("local_y_count of the pencil");
        return n_y_local_;
    }

    std::size_t local_y_offset() const
    {
        require_initialized("local_y_offset of the pencil");
        return pos_dir_x_ * n_y_local_;
    }

  private:
    // permute (only local data)
    void permute_distributed_x_z_y(const std::size_t slice_x, const std::size_t i) override;
    void permute_distributed_z_y_x(const std::size_t slice_y, const std::size_t i) override;

    // the four exchanges of a transform: the two between the FFTs (forward) and, unless the output stays transposed,
    // the two back to the original layout (back)
    enum class exchange_stage { forward, back };

    // split data for communication
    void split_vec(const std::size_t x, const exchange_stage stage);
    void split_permuted_vec(const std::size_t x, const exchange_stage stage);

    // communication of one of the four exchanges: the layout of the send buffer (values or permuted) and the stage
    // select the group (x or y direction) and the buffer scatter communication
    void communicate_scatter_vec(const std::size_t i, const exchange_stage stage);
    void communicate_scatter_permuted_vec(const std::size_t i, const exchange_stage stage);

    // all to all communication
    void communicate_all_to_all_vec(const exchange_stage stage);
    void communicate_all_to_all_permuted_vec(const exchange_stage stage);

    // locality information
    std::size_t localities_per_dir_;
    std::size_t pos_dir_x_;
    std::size_t pos_dir_y_;
    std::size_t generation_counter_x_;
    std::size_t generation_counter_y_;
    // block offsets of z: the localities with position i in y direction hold the z frequencies
    // [z_offsets_[i], z_offsets_[i + 1]) after the first exchange
    std::vector<std::size_t> z_offsets_;

    // send buffers of the exchanges back to the original layout (the buffers of the forward exchanges are values_prep_
    // and permuted_values_prep_); not allocated with transposed output
    vector_comm back_values_prep_;
    vector_comm back_permuted_values_prep_;

    // all_to_all of the group (0: x direction, 1: y direction)
    hpx::future<std::vector<vector_3d>>
    all_to_all_exchange(std::size_t group, std::vector<vector_3d> &&prep, std::size_t generation);
    // scatter through one hierarchical communicator per root (slot 2 i: x direction, 2 i + 1: y direction); needs an
    // HPX whose hierarchical communicators support a root site other than 0
    std::vector<std::optional<hpx::collectives::hierarchical_communicator>> hierarchical_scatter_communicators_;
    hpx::future<vector_3d> scatter_exchange(
        std::size_t slot, std::size_t root, std::size_t site, std::vector<vector_3d> &&prep, std::size_t generation);
};

}  // namespace hpxfft::fft3D::distributed::loop
#endif  // hpxfft_distributed_loop_3D_H_INCLUDED
