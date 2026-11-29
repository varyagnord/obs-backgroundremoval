#include "../file-stamp.hpp"
#include "../shared_input_layout.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <fcntl.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
using Word = std::uint16_t;
constexpr std::size_t Buffers = model_layout::Words.size();
constexpr std::size_t WorkBuffer = 0;
constexpr std::size_t RgbBuffer = model_layout::Shared;
constexpr std::size_t AlphaBuffer = model_layout::Output;
constexpr char LegacyPairEntry[] = "compose_pair";
constexpr char SharedWeightsPairPrefix[] = "compose_pair_shared_weights_";
constexpr char SharedWeightsSingleEntry[] = "compose_sequence_shared_weights";
constexpr char SharedWeightsTripletEntry[] = "compose_triplet_shared_weights";
constexpr char LegacySingleEntry[] = "compose_sequence";
thread_local std::array<char, 512> last_error{};

template<class F>
int checked(F &&operation) noexcept
{
    try {
        operation();
        return 0;
    } catch (const std::exception &error) {
        std::snprintf(last_error.data(), last_error.size(), "%s", error.what());
    } catch (...) {
        std::snprintf(last_error.data(), last_error.size(), "Unknown XRT error");
    }
    return -1;
}

xrt::elf open_image(const char *path)
{
    static std::mutex mutex;
    static std::optional<std::pair<ppmatting::FileStamp, xrt::elf>> cached;
    std::lock_guard guard(mutex);
    const auto stamp = ppmatting::file_stamp(path);
    if (stamp && cached && cached->first == *stamp)
        return cached->second;

    auto image = xrt::elf(path);
    // Only reuse the image if the file remained the same throughout parsing.
    if (stamp && stamp == ppmatting::file_stamp(path))
        cached.emplace(*stamp, image);
    return image;
}

std::shared_ptr<const xrt::bo> open_weights(const xrt::device &device, unsigned index, int fd, std::size_t bytes)
{
    struct Entry {
        unsigned device;
        ppmatting::FileStamp stamp;
        std::weak_ptr<const xrt::bo> buffer;
    };
    static std::mutex mutex;
    static std::vector<Entry> cache;
    std::lock_guard guard(mutex);
    const auto stamp = ppmatting::file_stamp(fd);
    if (!stamp || stamp->size < 0 || static_cast<std::size_t>(stamp->size) != bytes)
        throw std::runtime_error("The packed XRT weights have an unexpected size");
    std::erase_if(cache, [](const Entry &entry) { return entry.buffer.expired(); });
    for (const auto &entry : cache) {
        if (entry.device == index && entry.stamp == *stamp) {
            if (auto existing = entry.buffer.lock())
                return existing;
        }
    }

    auto buffer = std::make_shared<xrt::bo>(device, bytes, xrt::bo::flags::host_only, 0);
    auto *mapped = buffer->map<std::uint8_t *>();
    if (!mapped)
        throw std::runtime_error("XRT returned a null packed weight mapping");
    for (std::size_t offset = 0; offset < bytes;) {
        const auto received = pread(fd, mapped + offset, bytes - offset, static_cast<off_t>(offset));
        if (received < 0 && errno == EINTR)
            continue;
        if (received <= 0)
            throw std::runtime_error("Could not read the packed XRT weights");
        offset += static_cast<std::size_t>(received);
    }
    if (stamp != ppmatting::file_stamp(fd))
        throw std::runtime_error("The packed XRT weights changed while they were read");
    buffer->sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
    cache.push_back({index, *stamp, buffer});
    std::fprintf(stderr, "[obs-ppmatting-xdna] Allocated %zu bytes of shared XRT weights\n", bytes);
    return buffer;
}

struct Session {
    static constexpr auto MaxSharedSlots = 3 * shared_input_layout::PairSlots;

    xrt::device device;
    xrt::elf image;
    xrt::hw_context context;
    xrt::kernel kernel;
    std::shared_ptr<const xrt::bo> model_weights;
    xrt::bo single_workspace;
    xrt::bo single_weights;
    std::array<xrt::bo, MaxSharedSlots> shared;
    std::array<std::pair<dev_t, ino_t>, MaxSharedSlots> shared_ids{};
    std::array<xrt::bo, Buffers> buffers;
    std::array<xrt::run, MaxSharedSlots> runs;
    std::array<xrt::bo, Buffers> second_buffers;
    xrt::bo pair_workspace;
    xrt::bo pair_weights;
    xrt::kernel pair_kernel;
    xrt::run pair_run;
    std::array<xrt::bo, Buffers> third_buffers;
    xrt::kernel triplet_kernel;
    xrt::run triplet_run;
    const std::size_t slots_per_source;
    std::size_t shared_count;
    std::size_t active_run = 0;
    std::size_t weight_words = 0;
    xrt::run *submitted = nullptr;
    bool pair_enabled = false;

    Session(const char *path, unsigned index, std::size_t *words, Word **mapped,
            const int *fds, std::size_t count, int weight_fd)
        : device(index), image(open_image(path)), slots_per_source(count), shared_count(count)
    {
        if ((fds == nullptr) != (count == 0) ||
            (count && count != shared_input_layout::Slots && count != shared_input_layout::PairSlots))
            throw std::runtime_error("Invalid shared OBS input count");
        if (words[WorkBuffer] < model_layout::Words[WorkBuffer])
            throw std::runtime_error("The XRT workspace is smaller than the image layout");
        weight_words = words[WorkBuffer] - model_layout::Words[WorkBuffer];

        // Device-scoped buffer objects can be prepared while the XRT context starts.
        auto opening = std::async(std::launch::async, [this] { return xrt::hw_context(device, image); });
        const bool has_shared_single = has_entry(SharedWeightsSingleEntry);
        if (std::endian::native == std::endian::little && weight_fd >= 0 && weight_words && has_shared_single) {
            const auto pair = pair_entry(weight_words);
            if (!pair || !pair->starts_with(SharedWeightsPairPrefix))
                throw std::runtime_error("The XRT image does not export matching shared-weight entries");
            model_weights = open_weights(device, index, weight_fd, weight_words * sizeof(Word));
        }
        if (fds) {
            const auto required = words[RgbBuffer] * sizeof(Word) + shared_input_layout::LegacyComparisonBytes;
            for (std::size_t slot = 0; slot < shared_count; ++slot) {
                shared_ids[slot] = checked_shared_id(fds[slot], shared_ids, slot);
                shared[slot] = import_shared(fds[slot], required);
            }
        }
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            auto &buffer = buffers[i];
            const auto buffer_words = model_weights && i == WorkBuffer ? model_layout::Words[i] : words[i];
            buffer = fds && i == RgbBuffer
                ? shared[0]
                : xrt::bo(device, buffer_words * sizeof(Word), xrt::bo::flags::host_only, 0);
            mapped[i] = buffer.map<Word *>();
            if (!mapped[i])
                throw std::runtime_error("XRT returned a null BO mapping");
        }
        context = opening.get();
        if (has_shared_single && !model_weights && !has_entry(LegacySingleEntry)) {
            if (!weight_words)
                throw std::runtime_error("The shared-weight image requires packed weights");
            constexpr auto work_bytes = model_layout::Words[WorkBuffer] * sizeof(Word);
            single_workspace = xrt::bo(buffers[WorkBuffer], work_bytes, 0);
            single_weights = xrt::bo(buffers[WorkBuffer], weight_words * sizeof(Word), work_bytes);
        }
        kernel = xrt::ext::kernel(context, model_weights || single_weights
            ? "program_configuration:compose_sequence_shared_weights"
            : "program_configuration:compose_sequence");
        if (!shared_count)
            single_run(0);
        if (model_weights)
            words[WorkBuffer] = model_layout::Words[WorkBuffer];
    }

    ~Session()
    {
        if (submitted)
            checked([&] { submitted->abort(); });
    }

    static std::pair<dev_t, ino_t> checked_shared_id(int fd, const auto &ids, std::size_t used)
    {
        struct stat status{};
        if (fd < 0 || fstat(fd, &status) != 0)
            throw std::runtime_error("Invalid shared OBS input descriptor");
        const auto id = std::pair{status.st_dev, status.st_ino};
        const auto end = ids.begin() + used;
        if (std::find(ids.begin(), end, id) != end)
            throw std::runtime_error("The shared OBS surfaces must be distinct");
        return id;
    }

    xrt::bo import_shared(int fd, std::size_t required)
    {
        if (fd < 0)
            throw std::runtime_error("Invalid shared OBS input descriptor");
        auto buffer = xrt::bo(device, fd);
        if (buffer.size() < required || !buffer.map<Word *>())
            throw std::runtime_error("Invalid shared OBS input buffer");
        return buffer;
    }

    void attach_shared(const int *fds, std::size_t count, const Word *initialized)
    {
        const auto max_groups = supports_triplet() ? 3 : 2;
        if (!count || !fds || !initialized || submitted ||
            count != slots_per_source || shared_count < slots_per_source ||
            shared_count >= max_groups * slots_per_source)
            throw std::runtime_error("Adding shared inputs requires a matching idle input group");
        constexpr auto layout_bytes = model_layout::Words[RgbBuffer] * sizeof(Word);
        constexpr auto capacity = layout_bytes + shared_input_layout::LegacyComparisonBytes;
        auto ids = shared_ids;
        std::array<xrt::bo, shared_input_layout::PairSlots> buffers;
        for (std::size_t i = 0; i < count; ++i) {
            ids[shared_count + i] = checked_shared_id(fds[i], ids, shared_count + i);
            buffers[i] = import_shared(fds[i], capacity);
        }
        for (std::size_t i = 0; i < count; ++i) {
            auto &buffer = buffers[i];
            std::memcpy(buffer.map<void *>(), initialized, layout_bytes);
            buffer.sync(XCL_BO_SYNC_BO_TO_DEVICE, layout_bytes, 0);
        }
        for (std::size_t i = 0; i < count; ++i)
            shared[shared_count + i] = std::move(buffers[i]);
        shared_ids = ids;
        shared_count += count;
    }

    void detach_shared(unsigned group, Word **mapping)
    {
        if (!mapping || submitted || !slots_per_source || shared_count <= slots_per_source ||
            group >= shared_count / slots_per_source)
            throw std::runtime_error("Removing shared inputs requires a valid idle input group");
        auto *remaining = shared[group == 0 ? slots_per_source : 0].map<Word *>();
        if (!remaining)
            throw std::runtime_error("XRT returned a null input mapping");
        clear_pair();
        const auto first = group * slots_per_source;
        const auto retained = shared_count - slots_per_source;
        for (std::size_t slot = first; slot < shared_count; ++slot)
            runs[slot] = xrt::run{};
        if (group == 0)
            buffers[RgbBuffer] = shared[slots_per_source];
        for (std::size_t slot = first; slot < retained; ++slot) {
            shared[slot] = std::move(shared[slot + slots_per_source]);
            shared_ids[slot] = shared_ids[slot + slots_per_source];
        }
        for (std::size_t slot = retained; slot < shared_count; ++slot) {
            shared[slot] = xrt::bo{};
            shared_ids[slot] = {};
        }
        active_run = 0;
        shared_count = retained;
        *mapping = remaining;
    }

    xrt::run &single_run(std::size_t slot)
    {
        auto &run = runs.at(slot);
        if (!run) {
            xrt::run command(kernel);
            for (std::size_t i = 0; i < buffers.size(); ++i) {
                const auto &buffer = shared_count && i == RgbBuffer ? shared[slot]
                    : i == WorkBuffer && single_workspace ? single_workspace : buffers[i];
                command.set_arg(static_cast<int>(i), buffer);
            }
            if (model_weights)
                command.set_arg(static_cast<int>(Buffers), *model_weights);
            else if (single_weights)
                command.set_arg(static_cast<int>(Buffers), single_weights);
            run = std::move(command);
        }
        return run;
    }

    void dispatch(xrt::run &run)
    {
        submitted = &run;
        run.start();
        if (run.wait(std::chrono::milliseconds(2500)) != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("PP-MattingV2 XRT command did not complete");
        submitted = nullptr;
    }

    std::optional<std::string> pair_entry(std::size_t expected_words) const
    {
        bool legacy = false;
        for (const auto &definition : image.get_kernels()) {
            if (definition.get_name() != "program_configuration")
                continue;
            for (const auto &instance : definition.get_instances()) {
                auto name = instance.get_name();
                legacy = legacy || name == LegacyPairEntry;
                if (!name.starts_with(SharedWeightsPairPrefix))
                    continue;
                if (name != SharedWeightsPairPrefix + std::to_string(expected_words))
                    throw std::runtime_error("Packed weights do not match the XRT pair entry");
                return name;
            }
        }
        if (legacy)
            return std::string(LegacyPairEntry);
        return {};
    }

    bool has_entry(const char *name) const
    {
        for (const auto &definition : image.get_kernels()) {
            if (definition.get_name() != "program_configuration")
                continue;
            for (const auto &instance : definition.get_instances()) {
                if (instance.get_name() == name)
                    return true;
            }
        }
        return false;
    }

    bool supports_pair() const
    {
        return pair_entry(weight_words).has_value();
    }

    bool supports_triplet() const
    {
        return model_weights && has_entry(SharedWeightsTripletEntry);
    }

    xrt::bo allocate_batch_buffer(std::size_t index, bool shared_weights)
    {
        const auto size = shared_weights && index == WorkBuffer
            ? model_layout::Words[WorkBuffer] * sizeof(Word) : buffers[index].size();
        xrt::bo buffer(device, size, xrt::bo::flags::host_only, 0);
        auto *mapped = buffer.map<Word *>();
        if (!mapped)
            throw std::runtime_error("XRT returned a null batch mapping");
        if (shared_weights) {
            std::memset(mapped, 0, size);
            for (const auto &marker : model_layout::Markers) {
                if (marker.buffer != index) continue;
                for (std::size_t row = 0; row < marker.rows; ++row) {
                    for (std::size_t col = 0; col < marker.columns; ++col)
                        mapped[marker.offset + row * marker.row_stride + col * marker.pixel_stride] = 0x3f80;
                }
            }
        } else {
            std::memcpy(mapped, buffers[index].map<const void *>(), size);
        }
        buffer.sync(XCL_BO_SYNC_BO_TO_DEVICE, size, 0);
        return buffer;
    }

    void enable_pair(Word **output)
    {
        if (pair_enabled || shared_count < shared_input_layout::PairSlots)
            throw std::runtime_error("The XRT pair entry requires at least six shared input slots");
        const auto &work = buffers[WorkBuffer];
        constexpr auto work_bytes = model_layout::Words[WorkBuffer] * sizeof(Word);
        if (work.size() < work_bytes)
            throw std::runtime_error("The XRT workspace is smaller than the image layout");
        const auto weight_bytes = weight_words * sizeof(Word);
        const auto entry = pair_entry(weight_words);
        if (!entry)
            throw std::runtime_error("The XRT image does not have a paired entry");
        const bool shared_weights = *entry != LegacyPairEntry;
        auto candidate = pair_workspace ? pair_kernel
                                        : xrt::ext::kernel(context, "program_configuration:" + *entry);
        xrt::run command(candidate);
        auto workspace = pair_workspace, weights = pair_weights;
        if (shared_weights) {
            // Reuse the model weights and workspace already bound to this context.
            if (!workspace) {
                workspace = model_weights ? work : xrt::bo(work, work_bytes, 0);
                weights = model_weights ? *model_weights : xrt::bo(work, weight_bytes, work_bytes);
            }
            command.set_arg(static_cast<int>(2 * Buffers), weights);
        }
        auto other = second_buffers;
        for (std::size_t index = 0; index < buffers.size(); ++index) {
            const bool split_work = shared_weights && index == WorkBuffer;
            command.set_arg(static_cast<int>(index), split_work ? workspace : buffers[index]);
            if (index == RgbBuffer) {
                command.set_arg(static_cast<int>(Buffers + index), shared[0]);
                continue;
            }
            if (other[index]) {
                command.set_arg(static_cast<int>(Buffers + index), other[index]);
                continue;
            }
            other[index] = allocate_batch_buffer(index, shared_weights);
            command.set_arg(static_cast<int>(Buffers + index), other[index]);
        }
        *output = other[AlphaBuffer].map<Word *>();
        second_buffers = std::move(other);
        pair_workspace = std::move(workspace);
        pair_weights = std::move(weights);
        pair_kernel = std::move(candidate);
        pair_run = std::move(command);
        pair_enabled = true;
    }

    void enable_triplet(Word **output)
    {
        if (!pair_enabled || !pair_workspace || triplet_run || submitted || !supports_triplet())
            throw std::runtime_error("The XRT triplet requires an enabled shared-weight pair");
        auto candidate = third_buffers[AlphaBuffer] ? triplet_kernel
                                                   : xrt::ext::kernel(context, "program_configuration:compose_triplet_shared_weights");
        xrt::run command(candidate);
        auto extra = third_buffers;
        for (std::size_t index = 0; index < buffers.size(); ++index) {
            command.set_arg(static_cast<int>(index), index == WorkBuffer ? pair_workspace : buffers[index]);
            if (index == RgbBuffer) {
                command.set_arg(static_cast<int>(Buffers + index), shared[0]);
                command.set_arg(static_cast<int>(2 * Buffers + index), shared[0]);
                continue;
            }
            if (!extra[index])
                extra[index] = allocate_batch_buffer(index, true);
            command.set_arg(static_cast<int>(Buffers + index), second_buffers[index]);
            command.set_arg(static_cast<int>(2 * Buffers + index), extra[index]);
        }
        command.set_arg(static_cast<int>(3 * Buffers), *model_weights);
        *output = extra[AlphaBuffer].map<Word *>();
        if (!*output)
            throw std::runtime_error("XRT returned a null third-frame output");
        third_buffers = std::move(extra);
        triplet_kernel = std::move(candidate);
        triplet_run = std::move(command);
    }

    std::size_t release_idle_triplet()
    {
        if (!triplet_run || submitted)
            return 0;
        const auto bytes = third_buffers[WorkBuffer].size();
        triplet_run = xrt::run{};
        third_buffers[WorkBuffer] = xrt::bo{};
        return bytes;
    }

    std::size_t clear_triplet()
    {
        std::size_t bytes = 0;
        for (const auto &buffer : third_buffers) {
            if (buffer) bytes += buffer.size();
        }
        triplet_run = xrt::run{};
        triplet_kernel = xrt::kernel{};
        third_buffers = {};
        return bytes;
    }

    void clear_pair()
    {
        clear_triplet();
        pair_run = xrt::run{};
        pair_kernel = xrt::kernel{};
        pair_workspace = xrt::bo{};
        pair_weights = xrt::bo{};
        second_buffers = {};
        pair_enabled = false;
    }

    std::size_t release_idle_pair()
    {
        if (!pair_enabled || submitted || !pair_workspace)
            return 0;
        // Keep the smaller buffers and the kernel ready for the next pair.
        const auto bytes = second_buffers[WorkBuffer].size() + clear_triplet();
        pair_run = xrt::run{};
        second_buffers[WorkBuffer] = xrt::bo{};
        pair_enabled = false;
        return bytes;
    }
};
}

extern "C" {
void pp_prefetch_file(int fd) noexcept
{
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
}

const char *pp_xrt_error() noexcept { return last_error.data(); }

void *pp_xrt_open(const char *path, unsigned index, std::size_t *words, Word **mapped,
                  const int *fds, std::size_t count, int weight_fd) noexcept
{
    Session *result = nullptr;
    checked([&] { result = new Session(path, index, words, mapped, fds, count, weight_fd); });
    return result;
}

void pp_xrt_close(void *handle) noexcept { delete static_cast<Session *>(handle); }

int pp_xrt_attach_shared(void *handle, const int *fds, std::size_t count, const Word *initialized) noexcept
{
    return checked([&] { static_cast<Session *>(handle)->attach_shared(fds, count, initialized); });
}

int pp_xrt_detach_shared(void *handle, unsigned group, Word **mapping) noexcept
{
    return checked([&] { static_cast<Session *>(handle)->detach_shared(group, mapping); });
}

int pp_xrt_initialize_shared(void *handle, const Word *initialized) noexcept
{
    return checked([&] {
        auto &session = *static_cast<Session *>(handle);
        auto &slots = session.shared;
        constexpr auto bytes = model_layout::Words[RgbBuffer] * sizeof(Word);
        for (std::size_t slot = 0; slot < session.shared_count; ++slot) {
            std::memcpy(slots[slot].map<void *>(), initialized, bytes);
            slots[slot].sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
        }
    });
}

int pp_xrt_prepare_shared(void *handle, unsigned slot, int compare) noexcept
{
    int duplicate = 0;
    const int status = checked([&] {
        auto &session = *static_cast<Session *>(handle);
        if (slot >= session.shared_count)
            throw std::runtime_error("Invalid shared input slot");
        auto &input = session.shared.at(slot);
        if (compare) {
            constexpr auto offset = model_layout::Words[RgbBuffer] * sizeof(Word);
            constexpr auto legacy_bytes = shared_input_layout::LegacyComparisonBytes;
            input.sync(XCL_BO_SYNC_BO_FROM_DEVICE, legacy_bytes, offset);
            const auto *flags = input.map<const std::uint8_t *>() + offset;
            // Read blocks to avoid one load per byte from the write-combined DMA-BUF.
            alignas(64) static constexpr std::array<std::uint8_t, 256> unchanged{};
            alignas(64) static constexpr auto compact_unchanged = [] {
                auto bytes = unchanged;
                bytes[3] = shared_input_layout::CompactComparisonTag;
                return bytes;
            }();
            static_assert(legacy_bytes % unchanged.size() == 0);
            static_assert(shared_input_layout::ComparisonBytes % unchanged.size() == 0);
            const bool compact = flags[3] == shared_input_layout::CompactComparisonTag;
            const auto bytes = compact ? shared_input_layout::ComparisonBytes : legacy_bytes;
            const auto &first = compact ? compact_unchanged : unchanged;
            duplicate = std::memcmp(flags, first.data(), first.size()) == 0;
            for (std::size_t position = first.size(); duplicate && position < bytes; position += unchanged.size())
                duplicate = std::memcmp(flags + position, unchanged.data(), unchanged.size()) == 0;
            if (duplicate) return;
        }
        session.active_run = slot;
    });
    return status ? status : duplicate;
}

int pp_xrt_sync(void *handle, unsigned buffer, int read, std::size_t count, std::size_t offset) noexcept
{
    return checked([&] {
        auto &bo = static_cast<Session *>(handle)->buffers.at(buffer);
        bo.sync(read ? XCL_BO_SYNC_BO_FROM_DEVICE : XCL_BO_SYNC_BO_TO_DEVICE,
                count * sizeof(Word), offset * sizeof(Word));
    });
}

int pp_xrt_run(void *handle) noexcept
{
    return checked([&] {
        auto &session = *static_cast<Session *>(handle);
        session.dispatch(session.single_run(session.active_run));
    });
}

bool pp_xrt_supports_pair(void *handle) noexcept
{
    bool available = false;
    checked([&] { available = static_cast<Session *>(handle)->supports_pair(); });
    return available;
}

int pp_xrt_enable_pair(void *handle, Word **output) noexcept
{
    return checked([&] { static_cast<Session *>(handle)->enable_pair(output); });
}

std::size_t pp_xrt_release_idle_pair(void *handle) noexcept
{
    std::size_t bytes = 0;
    checked([&] { bytes = static_cast<Session *>(handle)->release_idle_pair(); });
    return bytes;
}

std::size_t pp_xrt_release_idle_triplet(void *handle) noexcept
{
    std::size_t bytes = 0;
    checked([&] { bytes = static_cast<Session *>(handle)->release_idle_triplet(); });
    return bytes;
}

int pp_xrt_run_shared_pair(void *handle, unsigned first, unsigned second) noexcept
{
    return checked([&] {
        auto &session = *static_cast<Session *>(handle);
        if (!session.pair_enabled || first == second ||
            first >= session.shared_count || second >= session.shared_count)
            throw std::runtime_error("Invalid XRT shared pair");
        session.pair_run.set_arg(static_cast<int>(RgbBuffer), session.shared[first]);
        session.pair_run.set_arg(static_cast<int>(Buffers + RgbBuffer), session.shared[second]);
        session.dispatch(session.pair_run);
        constexpr auto bytes = model_layout::Words[AlphaBuffer] * sizeof(Word);
        session.buffers[AlphaBuffer].sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
        session.second_buffers[AlphaBuffer].sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
    });
}

int pp_xrt_enable_triplet(void *handle, Word **output) noexcept
{
    return checked([&] { static_cast<Session *>(handle)->enable_triplet(output); });
}

bool pp_xrt_supports_triplet(void *handle) noexcept
{
    bool available = false;
    checked([&] { available = static_cast<Session *>(handle)->supports_triplet(); });
    return available;
}

int pp_xrt_run_shared_triplet(void *handle, unsigned first, unsigned second, unsigned third) noexcept
{
    return checked([&] {
        auto &session = *static_cast<Session *>(handle);
        if (!session.triplet_run || first == second || first == third || second == third ||
            first >= session.shared_count || second >= session.shared_count || third >= session.shared_count)
            throw std::runtime_error("Invalid XRT shared triplet");
        const std::array slots{first, second, third};
        for (std::size_t index = 0; index < slots.size(); ++index)
            session.triplet_run.set_arg(static_cast<int>(index * Buffers + RgbBuffer), session.shared[slots[index]]);
        session.dispatch(session.triplet_run);
        constexpr auto bytes = model_layout::Words[AlphaBuffer] * sizeof(Word);
        session.buffers[AlphaBuffer].sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
        session.second_buffers[AlphaBuffer].sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
        session.third_buffers[AlphaBuffer].sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
    });
}
}
