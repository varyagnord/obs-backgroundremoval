#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <obs-module.h>

#include "npu-adapter.hpp"
#include "npu/native-head/file-stamp.hpp"
#include "npu/native-head/shared_input_layout.hpp"

class SharedNpuSession;

class NpuCommandTurn {
    using Clock = std::chrono::steady_clock;

public:
    struct CapturePlan {
        uint64_t tick;
        Clock::time_point deadline;
    };

    NpuCommandTurn(NpuCommandTurn &&other) noexcept
        : session(std::exchange(other.session, nullptr)), first_single(other.first_single) {}
    ~NpuCommandTurn()
    {
        if (!session)
            return;
        auto &state = device();
        std::lock_guard lock(state.mutex);
        if (--state.users == 0) {
            state.active = nullptr;
            state.changed.notify_all();
        }
    }

    static NpuCommandTurn acquire(const SharedNpuSession *session, unsigned source, bool first_frame,
                                  bool triplet_context)
    {
        auto &state = device();
        std::unique_lock lock(state.mutex);
        const unsigned bit = 1u << source;
        Request request{session};
        state.waiting.push_back(&request);
        if (first_frame && state.turns_until_promotion == 0)
            prioritize_first_frame(state, request, triplet_context);
        try {
            state.changed.wait(lock, [&] {
                if (!state.active) {
                    const auto *next = state.waiting.front();
                    return next->session == session && (!next->first_single || next == &request);
                }
                return state.active == session && !state.closed && !(state.admitted & bit);
            });
        } catch (...) {
            std::erase(state.waiting, &request);
            state.changed.notify_all();
            throw;
        }
        std::erase(state.waiting, &request);
        if (!state.active) {
            state.active = session;
            state.admitted = 0;
            state.closed = request.first_single;
            state.capture_plan.reset();
            state.capture_inputs = 0;
            if (state.turns_until_promotion)
                --state.turns_until_promotion;
            state.changed.notify_all();
        }
        state.admitted |= bit;
        ++state.users;
        return NpuCommandTurn(session, request.first_single);
    }

    bool runs_first_single() const { return first_single; }

    CapturePlan triplet_capture_plan(uint64_t tick, Clock::time_point captured, std::chrono::nanoseconds window)
    {
        auto &state = device();
        std::unique_lock lock(state.mutex);
        if (state.capture_plan)
            return *state.capture_plan;
        if (++state.capture_inputs == 1) {
            state.capture_started = Clock::now();
            state.capture_tick = tick;
            state.capture_origin = captured;
        } else if (tick >= state.capture_tick) {
            state.capture_origin = tick > state.capture_tick ? captured : std::min(state.capture_origin, captured);
            state.capture_tick = tick;
        }
        if (state.capture_inputs < 3) {
            state.changed.wait_until(lock, state.capture_started + std::chrono::microseconds(800), [&] {
                return state.capture_plan.has_value() || state.capture_inputs == 3;
            });
        }
        if (state.capture_plan)
            return *state.capture_plan;

        constexpr auto budget = std::chrono::milliseconds(38);
        const auto now = Clock::now();
        const auto deadline = state.capture_started + std::chrono::milliseconds(5);
        const auto next_capture = state.capture_origin + window / 3;
        const bool defer = state.capture_tick && now + budget > state.capture_origin + window &&
                           next_capture <= deadline && now < next_capture + std::chrono::milliseconds(1);
        state.capture_plan = CapturePlan{state.capture_tick + defer, deadline};
        state.changed.notify_all();
        return *state.capture_plan;
    }

    static void close(const SharedNpuSession *session)
    {
        auto &state = device();
        std::lock_guard lock(state.mutex);
        if (state.active == session)
            state.closed = true;
    }

private:
    NpuCommandTurn(const SharedNpuSession *session, bool first_single)
        : session(session), first_single(first_single) {}

    struct Request {
        const SharedNpuSession *session;
        bool first_single = false;
    };

    struct State {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<const Request *> waiting;
        const SharedNpuSession *active = nullptr;
        unsigned users = 0, admitted = 0;
        unsigned turns_until_promotion = 0;
        bool closed = false;
        std::optional<CapturePlan> capture_plan;
        unsigned capture_inputs = 0;
        uint64_t capture_tick = 0;
        Clock::time_point capture_origin{}, capture_started{};
    };

    static void prioritize_first_frame(State &state, Request &entering, bool triplet_context)
    {
        const auto *session = entering.session;
        auto &waiting = state.waiting;
        const auto newcomer = waiting.end() - 1;
        const auto next = waiting.front()->session;
        if (triplet_context && (state.active != session || state.closed)) {
            entering.first_single = true;
            std::rotate(waiting.begin(), newcomer, waiting.end());
            state.turns_until_promotion = 4;
            return;
        }
        if (next == session)
            return;

        if (state.active == session) {
            if (!state.closed)
                return;
            // Give the next context its normal turn while the current peer finishes.
            const auto after_next = std::find_if(waiting.begin() + 1, newcomer, [next](const Request *request) {
                return request->session != next;
            });
            if (after_next != newcomer && (*after_next)->session != session) {
                std::rotate(after_next, newcomer, waiting.end());
                state.turns_until_promotion = 5;
            }
            return;
        }

        const auto peer = std::find_if(waiting.begin() + 1, newcomer, [&](const Request *request) {
            return request->session == session;
        });
        if (peer == newcomer)
            return;
        std::rotate(waiting.begin(), peer, peer + 1);
        // Count the promoted turn and three more before another filter can move ahead.
        state.turns_until_promotion = 4;
    }

    static State &device()
    {
        static State state;
        return state;
    }

    const SharedNpuSession *session;
    bool first_single;
};

class SharedNpuSession {
    using Revision = std::array<ppmatting::FileStamp, 2>;
    using Clock = std::chrono::steady_clock;
    static constexpr unsigned MaxSources = 3;

public:
    using Binding = std::pair<std::shared_ptr<SharedNpuSession>, unsigned>;

    static Binding open(const NpuAdapter &adapter, const char *image, const char *weights, const int *fds,
                        unsigned count)
    {
        const auto revision = read_revision(image, weights);
        if (!revision)
            return {};
        static std::mutex registry_mutex;
        static std::vector<std::weak_ptr<SharedNpuSession>> registry;
        std::lock_guard registry_lock(registry_mutex);
        std::erase_if(registry, [](const auto &session) { return session.expired(); });
        const unsigned fill_to = active_sources.load(std::memory_order_relaxed) >= 4 ? 2 : 1;
        for (unsigned before = 1; before <= fill_to; ++before) {
            for (const auto &session : registry) {
                if (auto existing = session.lock(); existing && existing->revision == *revision &&
                    existing->slots_per_source == count && existing->attached_sources() == before &&
                    (before == 1 || existing->may_use_triplets.load(std::memory_order_relaxed))) {
                    if (const auto source = existing->attach(fds, before)) {
                        active_sources.fetch_add(1, std::memory_order_relaxed);
                        return {std::move(existing), *source};
                    }
                }
            }
        }
        auto created = std::make_shared<SharedNpuSession>(adapter, image, weights, fds, count, *revision);
        if (!created->model || read_revision(image, weights) != revision)
            return {};
        if (created->supports_pair)
            registry.emplace_back(created);
        active_sources.fetch_add(1, std::memory_order_relaxed);
        return {std::move(created), 0};
    }

    SharedNpuSession(const NpuAdapter &api, const char *image, const char *weights, const int *fds,
                     unsigned count, Revision version)
        : adapter(api), model(count == shared_input_layout::PairSlots
                                  ? adapter.open_shared_pairs(image, weights, fds)
                                  : adapter.open_shared(image, weights, fds), adapter.close),
          revision(version), slots_per_source(count),
          supports_pair(adapter.supports_pair(model.get())),
          may_use_triplets(count == shared_input_layout::PairSlots && adapter.supports_triplet(model.get())) {}

    bool allows_source_pair(unsigned source) const
    {
        // A returning source should contribute its first fresh frame to its neighbors.
        if (prefers_triplet() && reuse_streak[source].load(std::memory_order_relaxed) >= idle_after_reuses)
            return false;
        const auto peers = active_groups.load(std::memory_order_relaxed) & ~(1u << source);
        for (unsigned peer = 0; peer < MaxSources; ++peer) {
            if ((peers & (1u << peer)) && reuse_streak[peer].load(std::memory_order_relaxed) < idle_after_reuses)
                return false;
        }
        return true;
    }
    bool prefers_triplet() const
    {
        return may_use_triplets.load(std::memory_order_relaxed) && attached_sources() == MaxSources;
    }
    bool aligns_triplet_capture() const
    {
        return prefers_triplet() && std::none_of(reuse_streak.begin(), reuse_streak.end(), [](const auto &streak) {
            return streak.load(std::memory_order_relaxed) >= idle_after_reuses;
        });
    }
    bool supports_source_pair() const { return slots_per_source == shared_input_layout::PairSlots && supports_pair; }
    bool contends_for_device() const
    {
        return active_sources.load(std::memory_order_relaxed) > 2;
    }
    NpuCommandTurn wait_turn(unsigned source, bool first_frame)
    {
        return NpuCommandTurn::acquire(this, source, first_frame, prefers_triplet());
    }

    bool enable_pair()
    {
        const auto lock = lock_for_work();
        return healthy && ensure_pair();
    }

    int compare_input(unsigned source, unsigned slot)
    {
        const auto lock = lock_for_work();
        if (!healthy || !groups[source])
            return -1;
        const int result = adapter.shared_changed(model.get(), input_slot(source, slot));
        if (result < 0)
            fail();
        return result;
    }

    bool run_source_pair(unsigned source, unsigned first, unsigned second, uint8_t *older, uint8_t *latest)
    {
        const auto lock = lock_for_work();
        if (!healthy || !groups[source])
            return false;
        release_idle_triplet();
        close_turn();
        if (ensure_pair() &&
            adapter.run_shared_pair(model.get(), input_slot(source, first), input_slot(source, second),
                                         older, latest))
            return true;
        fail();
        return false;
    }

    int run(unsigned source, unsigned slot, bool compare, uint64_t video_tick, Clock::time_point deadline,
            bool first_mask, bool first_single, uint8_t *mask)
    {
        Request request{source, slot, mask, deadline, first_mask};
        auto lock = lock_for_work();
        if (!healthy || !groups[source])
            return -1;
        const auto previous_reuse = std::exchange(reused_ticks[source], 0);
        if (first_single || attached_sources() < 2 || !can_pair)
            return run_single(request, compare);
        if (compare) {
            const auto difference = adapter.shared_changed(model.get(), input_slot(source, slot));
            if (difference < 0) {
                fail();
                return -1;
            }
            if (difference == 0) {
                reused_ticks[source] = video_tick;
                if (slots_per_source == shared_input_layout::PairSlots && video_tick && video_tick != previous_reuse) {
                    const auto count = reuse_streak[source].load(std::memory_order_relaxed);
                    if (count < idle_after_reuses)
                        reuse_streak[source].store(count + 1, std::memory_order_relaxed);
                }
                release_idle_pair();
                release_idle_triplet();
                changed.notify_all();
                return 1;
            }
        }
        if (const auto reused = reuse_streak[source].load(std::memory_order_relaxed)) {
            if (prefers_triplet() && reused >= idle_after_reuses)
                request.first_mask = true;
            reuse_streak[source].store(0, std::memory_order_relaxed);
        }
        const auto all_inputs_accounted_for = [&] {
            for (unsigned input = 0; input < MaxSources; ++input) {
                if (groups[input] && !pending[input] && !(video_tick && reused_ticks[input] == video_tick))
                    return false;
            }
            return true;
        };

        pending[source] = &request;
        const auto gather_time = prefers_triplet() ? std::chrono::microseconds(3200)
                                                    : std::chrono::microseconds(1200);
        try {
            changed.wait_for(lock, gather_time, [&] {
                return request.completed || all_inputs_accounted_for() || !can_pair || !healthy;
            });
        } catch (...) {
            pending[source] = nullptr;
            throw;
        }
        if (request.completed)
            return request.result;
        pending[source] = nullptr;
        if (!healthy)
            return -1;
        std::array<Request *, MaxSources> batch{&request};
        unsigned size = 1;
        for (auto *other : pending) {
            if (other) batch[size++] = other;
        }
        if (size < 2 || !can_pair)
            return run_single(request);
        if (!ensure_pair()) {
            can_pair = false;
            changed.notify_all();
            return run_single(request);
        }
        if (size == MaxSources) {
            const auto oldest = std::min_element(batch.begin(), batch.end(), [](const auto *left, const auto *right) {
                return left->deadline < right->deadline;
            });
            const auto fits = [&] { return Clock::now() + std::chrono::milliseconds(38) <= (*oldest)->deadline; };
            const auto first_masks = std::count_if(batch.begin(), batch.end(), [](const auto *input) {
                return input->first_mask;
            });
            const bool serve_first_in_pair = first_masks == 1;
            if (!serve_first_in_pair && fits() && !ensure_triplet()) {
                --size;
            } else if (serve_first_in_pair || !fits()) {
                auto omitted = oldest;
                if (first_masks || Clock::now() + std::chrono::milliseconds(29) <= (*oldest)->deadline) {
                    omitted = std::min_element(batch.begin(), batch.end(), [&](const auto *left, const auto *right) {
                        return std::tuple{left->first_mask, deadline_drops[left->source], left->deadline} <
                               std::tuple{right->first_mask, deadline_drops[right->source], right->deadline};
                    });
                }
                auto &dropped = **omitted;
                ++deadline_drops[dropped.source];
                dropped.result = 2;
                dropped.completed = true;
                pending[dropped.source] = nullptr;
                std::swap(*omitted, batch[--size]);
            }
        }
        std::sort(batch.begin(), batch.begin() + size, [](const auto *left, const auto *right) {
            return left->source < right->source;
        });
        for (unsigned index = 0; index < size; ++index)
            pending[batch[index]->source] = nullptr;
        dispatch(batch, size);
        changed.notify_all();
        return request.result;
    }

    void leave(unsigned source)
    {
        std::lock_guard lock(mutex);
        if (attached_sources() > 1 && healthy) {
            const auto physical = *groups[source];
            if (adapter.detach_shared(model.get(), physical)) {
                for (auto &group : groups) {
                    if (group && *group > physical) --*group;
                }
            } else {
                fail();
            }
        }
        groups[source].reset();
        active_groups.fetch_and(~(1u << source), std::memory_order_relaxed);
        active_sources.fetch_sub(1, std::memory_order_relaxed);
        deadline_drops.fill(0);
        reused_ticks[source] = 0;
        for (auto &count : reuse_streak)
            count.store(0, std::memory_order_relaxed);
        paired = triplet_ready = false;
        can_pair = healthy && attached_sources() > 1;
        changed.notify_all();
        if (!attached_sources() && pairs)
            blog(LOG_INFO, "[obs-ppmatting-xdna] Shared XRT context completed %llu pairs and %llu single commands",
                 static_cast<unsigned long long>(pairs), static_cast<unsigned long long>(singles));
        if (!attached_sources() && triplets)
            blog(LOG_INFO, "[obs-ppmatting-xdna] Shared XRT context completed %llu triplets",
                 static_cast<unsigned long long>(triplets));
    }

private:
    // Let a neighbor work on consecutive frames after exact RGB reuse on several OBS ticks.
    static constexpr unsigned idle_after_reuses = 4;

    struct Request {
        unsigned source, slot;
        uint8_t *mask;
        Clock::time_point deadline;
        bool first_mask;
        int result = -1;
        bool completed = false;
    };

    static std::optional<Revision> read_revision(const char *image, const char *weights)
    {
        const auto image_version = ppmatting::file_stamp(image);
        const auto weights_version = ppmatting::file_stamp(weights);
        if (!image_version || !weights_version)
            return {};
        return Revision{*image_version, *weights_version};
    }

    unsigned attached_sources() const
    {
        return std::popcount(active_groups.load(std::memory_order_relaxed));
    }

    std::optional<unsigned> attach(const int *fds, unsigned before)
    {
        // Give an incoming filter a chance to attach before the live worker submits its next frame.
        attaching.store(true, std::memory_order_release);
        std::unique_lock lock(mutex, std::defer_lock);
        try {
            lock.lock();
        } catch (...) {
            attaching.store(false, std::memory_order_release);
            changed.notify_all();
            throw;
        }
        const unsigned source = std::find(groups.begin(), groups.end(), std::nullopt) - groups.begin();
        const auto attach_group = slots_per_source == shared_input_layout::PairSlots
            ? adapter.attach_shared_pairs : adapter.attach_shared;
        const bool joined = healthy && source < MaxSources && attached_sources() == before && supports_pair &&
                            attach_group(model.get(), fds);
        if (joined) {
            groups[source] = before;
            deadline_drops.fill(0);
            can_pair = true;
            active_groups.fetch_or(1u << source, std::memory_order_relaxed);
        }
        attaching.store(false, std::memory_order_release);
        changed.notify_all();
        return joined ? std::optional{source} : std::nullopt;
    }

    std::unique_lock<std::mutex> lock_for_work()
    {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return !attaching.load(std::memory_order_acquire); });
        return lock;
    }

    unsigned input_slot(unsigned source, unsigned slot) const
    {
        return *groups[source] * slots_per_source + slot;
    }

    bool ensure_pair()
    {
        if (!paired)
            paired = adapter.enable_pair(model.get());
        return paired;
    }

    bool ensure_triplet()
    {
        if (!triplet_ready && prefers_triplet()) {
            triplet_ready = adapter.enable_triplet(model.get());
            if (triplet_ready)
                last_triplet = Clock::now();
            else
                may_use_triplets.store(false, std::memory_order_relaxed);
        }
        return triplet_ready;
    }

    void fail()
    {
        healthy = false;
        changed.notify_all();
    }

    void close_turn()
    {
        if (contends_for_device())
            NpuCommandTurn::close(this);
    }

    void release_idle_pair()
    {
        if (slots_per_source != shared_input_layout::Slots || !paired)
            return;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_pair < std::chrono::seconds(5))
            return;
        last_pair = now;
        const auto bytes = adapter.release_idle_pair(model.get());
        if (bytes) {
            paired = triplet_ready = false;
            blog(LOG_INFO, "[obs-ppmatting-xdna] Released %zu bytes of idle paired XRT buffers", bytes);
        }
    }

    void release_idle_triplet()
    {
        if (!triplet_ready)
            return;
        const auto now = Clock::now();
        if (now - last_triplet < std::chrono::seconds(5))
            return;
        last_triplet = now;
        const auto bytes = adapter.release_idle_triplet(model.get());
        if (bytes) {
            triplet_ready = false;
            blog(LOG_INFO, "[obs-ppmatting-xdna] Released %zu bytes of idle triplet XRT workspace", bytes);
        }
    }

    int run_single(Request &request, bool compare = false)
    {
        if (!healthy)
            return -1;
        release_idle_pair();
        release_idle_triplet();
        close_turn();
        const auto result = adapter.run_shared(model.get(), input_slot(request.source, request.slot),
                                                    compare, request.mask);
        if (result == 0)
            ++singles;
        else if (result < 0)
            fail();
        return result;
    }

    void dispatch(const std::array<Request *, MaxSources> &batch, unsigned count)
    {
        close_turn();
        bool ok;
        if (count == MaxSources) {
            ++triplets;
            const std::array slots{input_slot(batch[0]->source, batch[0]->slot),
                                   input_slot(batch[1]->source, batch[1]->slot),
                                   input_slot(batch[2]->source, batch[2]->slot)};
            const std::array mattes{batch[0]->mask, batch[1]->mask, batch[2]->mask};
            ok = adapter.run_shared_triplet(model.get(), &slots, &mattes);
            if (ok)
                last_triplet = Clock::now();
        } else {
            release_idle_triplet();
            ++pairs;
            const auto &first = *batch[0], &second = *batch[1];
            ok = adapter.run_shared_pair(model.get(), input_slot(first.source, first.slot),
                                              input_slot(second.source, second.slot), first.mask, second.mask);
        }
        for (unsigned index = 0; index < count; ++index) {
            batch[index]->result = ok ? 0 : -1;
            batch[index]->completed = true;
        }
        if (!ok)
            fail();
        else if (slots_per_source == shared_input_layout::Slots)
            last_pair = std::chrono::steady_clock::now();
    }

    const NpuAdapter &adapter;
    NpuAdapter::Model model;
    const Revision revision;
    const unsigned slots_per_source;
    const bool supports_pair;
    std::mutex mutex;
    std::condition_variable changed;
    std::array<Request *, MaxSources> pending{};
    std::array<uint64_t, MaxSources> reused_ticks{};
    std::array<uint64_t, MaxSources> deadline_drops{};
    std::array<std::atomic<unsigned>, MaxSources> reuse_streak{};
    std::array<std::optional<unsigned>, MaxSources> groups{0};
    static inline std::atomic_uint active_sources = 0;
    std::atomic_uint active_groups = 1;
    std::atomic_bool may_use_triplets;
    std::atomic_bool attaching = false;
    bool healthy = true, can_pair = false, paired = false, triplet_ready = false;
    std::chrono::steady_clock::time_point last_pair{};
    Clock::time_point last_triplet{};
    uint64_t pairs = 0, triplets = 0, singles = 0;
};
