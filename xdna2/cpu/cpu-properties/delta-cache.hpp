#pragma once

#include <openvino/runtime/tensor.hpp>
#include <zstd.h>

#include <filesystem>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace delta_cache {

class MappedFile {
public:
    MappedFile(const std::filesystem::path &path, std::size_t limit)
    {
        const int file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (file < 0)
            throw std::runtime_error("Cannot open model file");
        struct stat status {};
        if (::fstat(file, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size <= 0 ||
            static_cast<uint64_t>(status.st_size) > limit) {
            ::close(file);
            throw std::runtime_error("Invalid model file size");
        }
        size_ = static_cast<std::size_t>(status.st_size);
        const void *mapping = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file, 0);
        if (mapping == MAP_FAILED) {
            ::close(file);
            throw std::runtime_error("Cannot map model file");
        }
        descriptor_ = file;
        data_ = mapping;
    }

    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;
    ~MappedFile()
    {
        ::munmap(const_cast<void *>(data_), size_);
        ::close(descriptor_);
    }

    const void *data() const { return data_; }
    std::size_t size() const { return size_; }
    int descriptor() const { return descriptor_; }

private:
    const void *data_ = nullptr;
    std::size_t size_ = 0;
    int descriptor_ = -1;
};

inline ov::Tensor restore(const MappedFile &patch, const void *dictionary, std::size_t dictionary_size)
{
    constexpr std::size_t mib = 1024 * 1024;
    const auto restored_size = ZSTD_getFrameContentSize(patch.data(), patch.size());
    if (restored_size == 0 || restored_size > 64 * mib)
        throw std::runtime_error("Invalid compiled model size");
    const auto size = static_cast<std::size_t>(restored_size);
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> context(ZSTD_createDCtx(), &ZSTD_freeDCtx);
    if (!context)
        throw std::bad_alloc();
    if (ZSTD_isError(ZSTD_DCtx_setParameter(context.get(), ZSTD_d_windowLogMax, 26)))
        throw std::runtime_error("Cannot bound model decompression window");
    ov::Tensor data(ov::element::u8, {size});
    const auto written = ZSTD_decompress_usingDict(context.get(), data.data(), size, patch.data(), patch.size(),
                                                   dictionary, dictionary_size);
    if (ZSTD_isError(written))
        throw std::runtime_error(ZSTD_getErrorName(written));
    if (written != size)
        throw std::runtime_error("Unexpected compiled model size");
    return data;
}

inline ov::Tensor restore(const std::filesystem::path &delta, const std::filesystem::path &weights)
{
    constexpr std::size_t mib = 1024 * 1024;
    const MappedFile patch(delta, 4 * mib), original(weights, 64 * mib);
    return restore(patch, original.data(), original.size());
}

} // namespace delta_cache
