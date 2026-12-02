#pragma once

#include "../cpu-properties/delta-cache.hpp"
#include "artifact-sha.hpp"

#include <algorithm>
#include <openvino/openvino.hpp>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <openssl/evp.h>
#ifdef PP_SPARSE_CHUNK_DIGEST
#include <thread>
#endif

namespace sparse_cache {

class StartupTrace {
public:
    void mark(const char *phase)
    {
#ifdef PP_SPARSE_STARTUP_TRACE
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[ppmatting-startup] %s %.3f ms\n", phase,
                     std::chrono::duration<double, std::milli>(now - start).count());
        start = now;
#else
        (void)phase;
#endif
    }

private:
#ifdef PP_SPARSE_STARTUP_TRACE
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
#endif
};

struct PackSpec {
    std::size_t offset, out, in, positions, block;
};

#include "dictionary-spec.hpp"

#ifdef PP_SPARSE_MMAP_DICT
class MappedDictionary {
public:
    MappedDictionary(const delta_cache::MappedFile &weights, std::size_t size) : size_(size)
    {
        void *storage = ::mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (storage == MAP_FAILED)
            throw std::runtime_error("Cannot allocate the sparse dictionary");
        data_ = static_cast<uint32_t *>(storage);
        const long page = ::sysconf(_SC_PAGESIZE);
        const auto prefix = page > 0 ? weights.size() / static_cast<std::size_t>(page) * static_cast<std::size_t>(page) : 0;
        // The entire range already belongs to this object. Remap only the full-page
        // prefix, so the mutable tail never extends past the end of the weights file.
        if (prefix && ::mmap(storage, prefix, PROT_READ, MAP_PRIVATE | MAP_FIXED,
                            weights.descriptor(), 0) == MAP_FAILED) {
            ::munmap(storage, size_);
            throw std::runtime_error("Cannot map the sparse dictionary prefix");
        }
        std::memcpy(static_cast<char *>(storage) + prefix,
                    static_cast<const char *>(weights.data()) + prefix, weights.size() - prefix);
    }

    MappedDictionary(const MappedDictionary &) = delete;
    MappedDictionary &operator=(const MappedDictionary &) = delete;
    ~MappedDictionary() { ::munmap(data_, size_); }
    uint32_t *get() const { return data_; }

private:
    uint32_t *data_ = nullptr;
    std::size_t size_;
};
#endif

inline ov::Tensor unpack(const delta_cache::MappedFile &weights, const delta_cache::MappedFile &patch, StartupTrace &trace)
{
    if (weights.size() % sizeof(uint32_t))
        throw std::runtime_error("Unaligned model dictionary");
    std::size_t elements = weights.size() / sizeof(uint32_t);
    for (const auto &spec : packs) {
        const auto count = spec.out * spec.in * spec.positions;
        if (spec.offset > weights.size() || count > (weights.size() - spec.offset) / sizeof(uint32_t))
            throw std::runtime_error("Sparse weights fall outside the dictionary");
        elements += count;
    }
#ifdef PP_SPARSE_MMAP_DICT
    MappedDictionary dictionary(weights, elements * sizeof(uint32_t));
#else
    auto dictionary = std::make_unique_for_overwrite<uint32_t[]>(elements);
    std::memcpy(dictionary.get(), weights.data(), weights.size());
#endif
    trace.mark("dictionary-copy");
    auto *dest = dictionary.get() + weights.size() / sizeof(uint32_t);
    for (const auto &spec : packs) {
        const auto *source = dictionary.get() + spec.offset / sizeof(uint32_t);
        for (std::size_t block = 0; block < spec.out; block += spec.block)
            for (std::size_t pos = 0; pos < spec.positions; ++pos)
                for (std::size_t in = 0; in < spec.in; ++in)
                    for (std::size_t out = block; out < std::min(spec.out, block + spec.block); ++out)
                        *dest++ = source[(out * spec.in + in) * spec.positions + pos];
    }
    trace.mark("dictionary-repack");
    auto data = delta_cache::restore(patch, dictionary.get(), elements * sizeof(uint32_t));
    trace.mark("dictionary-decode");
    return data;
}

inline bool digest_matches(const void *data, std::size_t size, std::string_view expected)
{
    std::array<unsigned char, 32> digest{};
    unsigned int length = 0;
    if (EVP_Digest(data, size, digest.data(), &length, EVP_sha256(), nullptr) != 1 || length != digest.size())
        return false;
    constexpr char digits[] = "0123456789abcdef";
    for (std::size_t i = 0; i < digest.size(); ++i)
        if (digits[digest[i] >> 4] != expected[2 * i] || digits[digest[i] & 15] != expected[2 * i + 1])
            return false;
    return true;
}

inline void require_digest(const delta_cache::MappedFile &file, std::string_view expected)
{
    if (!digest_matches(file.data(), file.size(), expected))
        throw std::runtime_error("Model artifact digest mismatch");
}

inline void verify_weights(const delta_cache::MappedFile &weights)
{
#ifdef PP_SPARSE_CHUNK_DIGEST
    if (weights.size() != artifact_sha::weights_size)
        throw std::runtime_error("Model artifact digest mismatch");
    std::array<bool, 3> good{};
    const auto test = [&](std::size_t index) {
        const auto start = index * weights.size() / good.size();
        const auto end = (index + 1) * weights.size() / good.size();
        good[index] = digest_matches(static_cast<const char *>(weights.data()) + start, end - start,
                                     artifact_sha::weight_chunks[index]);
    };
    {
        const std::jthread first(test, 0), second(test, 1);
        test(2);
    }
    if (!std::all_of(good.begin(), good.end(), [](bool value) { return value; }))
        throw std::runtime_error("Model artifact digest mismatch");
#else
    require_digest(weights, artifact_sha::weights);
#endif
}

inline ov::Tensor prepare(ov::Core &core, const std::filesystem::path &model,
                          const std::filesystem::path &weights, StartupTrace &trace)
{
    constexpr auto mib = 1024 * 1024;
    const delta_cache::MappedFile patch(model.parent_path() / "ppmatting-int8.sparse.zst", 4 * mib);
    const delta_cache::MappedFile xml(model, 4 * mib), original(weights, 64 * mib);
    trace.mark("map");
    require_digest(xml, artifact_sha::model);
    verify_weights(original);
    require_digest(patch, artifact_sha::patch);
    trace.mark("digest");
    const auto versions = core.get_versions("CPU");
    if (std::string_view(versions.at("CPU").buildNumber) != "2026.5.0-23836-f36b4c17f38-releases/2026/5")
        throw std::runtime_error("Incompatible OpenVINO build");
    trace.mark("openvino-plugin");
    return unpack(original, patch, trace);
}

inline ov::CompiledModel open(ov::Core &core, const std::filesystem::path &model,
                              const std::filesystem::path &weights, const ov::AnyMap &properties)
{
    StartupTrace trace;
    auto data = prepare(core, model, weights, trace);
    auto model_instance = core.import_model(data, "CPU", properties);
    trace.mark("openvino-import");
    return model_instance;
}

} // namespace sparse_cache
