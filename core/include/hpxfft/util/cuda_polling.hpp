#pragma once
#ifndef hpxfft_util_cuda_polling_H_INCLUDED
#define hpxfft_util_cuda_polling_H_INCLUDED

namespace hpxfft::util
{
// Reference to the process-wide polling of CUDA events on the default thread pool of HPX (futures of CUDA events need
// it). HPX keeps a single polling function per pool and its enable_user_polling unregisters it unconditionally, so
// the GPU classes must not each own one: destroying one object would stop the polling for every other live object.
// The first acquired reference turns the polling on, the last released one turns it off. Move only; a default
// constructed handle holds no reference. Plain C++ header (no HPX headers): safe for nvcc and the host compiler.
class cuda_polling
{
  public:
    cuda_polling() noexcept = default;

    // a handle that holds a reference (needs a running HPX runtime)
    static cuda_polling acquire();

    cuda_polling(const cuda_polling &) = delete;
    cuda_polling &operator=(const cuda_polling &) = delete;

    cuda_polling(cuda_polling &&other) noexcept :
        held_(other.held_)
    {
        other.held_ = false;
    }

    cuda_polling &operator=(cuda_polling &&other) noexcept
    {
        if (this != &other)
        {
            release();
            held_ = other.held_;
            other.held_ = false;
        }
        return *this;
    }

    ~cuda_polling() { release(); }

    explicit operator bool() const noexcept { return held_; }

  private:
    void release() noexcept;

    bool held_ = false;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_cuda_polling_H_INCLUDED
