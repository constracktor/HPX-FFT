#ifndef buffer_pool_H_INCLUDED
#define buffer_pool_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <new>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace hpxfft::util
{
namespace detail
{
// Recycling of large buffers, on by default (HPXFFT_BUFFER_POOL=0 switches it off). Freed buffers of at least 1 MiB are
// kept per size and handed out again, so repeated exchanges reuse the same memory: its pages stay mapped and a
// registration cache of the network layer can hit. The memory stays in the pool until release_buffer_pool().
struct buffer_pool
{
    static constexpr std::size_t min_bytes = std::size_t(1) << 20;
    std::mutex mutex;
    std::unordered_map<std::size_t, std::vector<void *>> free_lists;
    bool enabled = [] {
        const char *e = std::getenv("HPXFFT_BUFFER_POOL");
        return e == nullptr || e[0] != '0';
    }();
    void release()
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto &kv : free_lists)
            for (void *p : kv.second)
                std::free(p);
        free_lists.clear();
    }
    void *get(std::size_t bytes)
    {
        if (enabled && bytes >= min_bytes)
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = free_lists.find(bytes);
            if (it != free_lists.end() && !it->second.empty())
            {
                void *p = it->second.back();
                it->second.pop_back();
                return p;
            }
        }
        void *p = std::malloc(bytes);
        if (p == nullptr)
            throw std::bad_alloc();
        return p;
    }
    void put(void *p, std::size_t bytes)
    {
        if (enabled && bytes >= min_bytes)
        {
            std::lock_guard<std::mutex> lock(mutex);
            free_lists[bytes].push_back(p);
            return;
        }
        std::free(p);
    }
};
inline buffer_pool &get_buffer_pool()
{
    // never destroyed: vectors with static storage duration may free their buffers after main
    static buffer_pool *pool = new buffer_pool;
    return *pool;
}
// types that need no construction or destruction use the pool, others new[] and delete[]
template <typename T>
inline constexpr bool pooled_v = std::is_trivially_default_constructible_v<T> && std::is_trivially_destructible_v<T>;

// uninitialized storage for n elements (nullptr for n = 0)
template <typename T>
inline T *buffer_alloc(std::size_t n)
{
    if (n == 0)
        return nullptr;
    if constexpr (pooled_v<T>)
        return static_cast<T *>(get_buffer_pool().get(n * sizeof(T)));
    else
        return new T[n];
}
// value-initialized storage for n elements
template <typename T>
inline T *buffer_alloc_zeroed(std::size_t n)
{
    if (n == 0)
        return nullptr;
    if constexpr (pooled_v<T>)
    {
        T *p = buffer_alloc<T>(n);
        std::fill(p, p + n, T());
        return p;
    }
    else
        return new T[n]();
}
template <typename T>
inline void buffer_free(T *p, std::size_t n)
{
    if (p == nullptr)
        return;
    if constexpr (pooled_v<T>)
        get_buffer_pool().put(p, n * sizeof(T));
    else
        delete[] p;
}
}  // namespace detail

// frees the buffers kept by the pool
inline void release_buffer_pool() { detail::get_buffer_pool().release(); }
}  // namespace hpxfft::util
#endif  // buffer_pool_H_INCLUDED
