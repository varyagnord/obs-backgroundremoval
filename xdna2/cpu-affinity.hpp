#pragma once

#include <sched.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <fstream>
#include <set>
#include <string>
#include <string_view>

class CpuAffinity {
public:
    explicit CpuAffinity(int threads)
    {
        if (threads <= 0 || sched_getaffinity(0, sizeof(original), &original) != 0)
            return;
        available_cores = physical_cores(original);
        // Linux hybrid PMUs identify the core type even when turbo or cpufreq is disabled.
        cpu_set_t preferred{};
        if (!intel_p_cores(preferred) && !frequency_classes(original, preferred))
            return;
        CPU_AND(&preferred, &original, &preferred);
        const int cores = physical_cores(preferred);
        if (cores >= threads && sched_setaffinity(0, sizeof(preferred), &preferred) == 0) {
            active = true;
            available_cores = cores;
            preferred_cores = cores;
        }
    }

    ~CpuAffinity()
    {
        if (active)
            sched_setaffinity(0, sizeof(original), &original);
    }

    CpuAffinity(const CpuAffinity &) = delete;
    CpuAffinity &operator=(const CpuAffinity &) = delete;
    int fast_cores() const { return preferred_cores; }
    int cores() const { return available_cores; }

    static bool current_uses_intel_p_cores()
    {
        cpu_set_t allowed{}, preferred{}, common{};
        if (!intel_p_cores(preferred) || sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
            return false;
        CPU_AND(&common, &allowed, &preferred);
        return CPU_EQUAL(&common, &allowed);
    }

private:
    static bool parse_cpu_list(std::string_view text, cpu_set_t &mask)
    {
        const auto *pos = text.data(), *end = pos + text.size();
        while (pos != end) {
            int first = -1;
            const auto one = std::from_chars(pos, end, first);
            if (one.ec != std::errc{} || first < 0) return false;
            pos = one.ptr;
            int last = first;
            if (pos != end && *pos == '-') {
                const auto range = std::from_chars(pos + 1, end, last);
                if (range.ec != std::errc{} || last < first) return false;
                pos = range.ptr;
            }
            for (int cpu = first; cpu <= std::min(last, CPU_SETSIZE - 1); ++cpu)
                CPU_SET(cpu, &mask);
            if (pos == end) return true;
            if (*pos++ != ',') return false;
        }
        return false;
    }

    static bool intel_p_cores(cpu_set_t &preferred)
    {
        std::ifstream core_pmu("/sys/bus/event_source/devices/cpu_core/cpus");
        std::ifstream atom_pmu("/sys/bus/event_source/devices/cpu_atom/cpus");
        std::string list;
        return atom_pmu && core_pmu >> list && parse_cpu_list(list, preferred);
    }

    // Some hybrid processors, including earlier AMD configurations, lack separate hybrid PMUs.
    static bool frequency_classes(const cpu_set_t &allowed, cpu_set_t &preferred)
    {
        std::array<long, CPU_SETSIZE> frequencies{};
        long slowest = 0, fastest = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) continue;
            std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq");
            auto &frequency = frequencies[cpu];
            if (!(file >> frequency) || frequency <= 0) return false;
            slowest = slowest ? std::min(slowest, frequency) : frequency;
            fastest = std::max(fastest, frequency);
        }
        if (!slowest || fastest < 1.25 * slowest) return false;
        CPU_ZERO(&preferred);
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (frequencies[cpu] >= 0.95 * fastest) CPU_SET(cpu, &preferred);
        return true;
    }

    static int physical_cores(const cpu_set_t &mask)
    {
        std::set<std::string> siblings;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &mask)) continue;
            std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                               "/topology/thread_siblings_list");
            std::string ids;
            if (!(file >> ids))
                return std::min(CPU_COUNT(&mask), 4);
            siblings.insert(ids);
        }
        return static_cast<int>(siblings.size());
    }

    cpu_set_t original{};
    bool active = false;
    int available_cores = 4;
    int preferred_cores = 0;
};
