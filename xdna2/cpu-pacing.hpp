#pragma once

#include <chrono>

class CpuPacing {
public:
    using Clock = std::chrono::steady_clock;
    enum class Plan { Camera, Reserve, Fast };

    Plan select(bool paced, Clock::time_point now) const
    {
        if (!paced || now < fast_until)
            return Plan::Fast;
        if (now < reserve_until)
            return Plan::Reserve;
        return Plan::Camera;
    }

    void observe(Plan used, bool paced, Clock::time_point start, Clock::time_point end)
    {
        // A temporary fallback while a model is compiling must not extend its timer.
        if (!paced || used == Plan::Fast || used != select(paced, start) ||
            end - start <= std::chrono::milliseconds(26)) {
            reset();
            return;
        }
        if (used != previous)
            reset();
        previous = used;
        if (++late_frames == 3) {
            auto &until = used == Plan::Camera ? reserve_until : fast_until;
            until = end + std::chrono::seconds(5);
            reset();
        }
    }

    void reset() { late_frames = 0; }

private:
    Clock::time_point reserve_until{}, fast_until{};
    Plan previous = Plan::Fast;
    unsigned late_frames = 0;
};
