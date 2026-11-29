#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

class FrameTimeline {
public:
    explicit FrameTimeline(const char *directory, const char *source_uuid)
    {
        if (!directory || !*directory || !source_uuid)
            return;
        const std::string_view uuid(source_uuid);
        if (uuid.size() != 36 || uuid.find_first_not_of("0123456789abcdefABCDEF-") != uuid.npos)
            return;
        path = std::filesystem::path(directory) / (std::string(uuid) + ".csv");
        render_events.reserve(capacity);
        worker_events.reserve(capacity);
    }

    bool enabled() const { return !path.empty(); }
    void render(const char *name, uint64_t frame) { capture(render_events, name, frame); }
    void worker(const char *name, uint64_t frame) { capture(worker_events, name, frame); }

    bool write() const
    {
        if (!enabled())
            return true;
        std::ofstream out(path);
        out << "thread,event,frame,monotonic_ns\n";
        const auto write_events = [&](const char *thread, const std::vector<Event> &events) {
            for (const auto &event : events)
                out << thread << ',' << event.name << ',' << event.frame << ',' << event.ns << '\n';
        };
        write_events("render", render_events);
        write_events("worker", worker_events);
        out.flush();
        return out.good() && render_events.size() < capacity && worker_events.size() < capacity;
    }

private:
    struct Event {
        const char *name;
        uint64_t frame;
        int64_t ns;
    };
    static constexpr size_t capacity = 16'384;
    std::filesystem::path path;
    // Each producer owns its vector until the worker has joined and graphics are idle.
    std::vector<Event> render_events, worker_events;

    void capture(std::vector<Event> &events, const char *name, uint64_t frame)
    {
        if (!enabled() || events.size() == capacity)
            return;
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        events.push_back({name, frame, std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()});
    }
};
