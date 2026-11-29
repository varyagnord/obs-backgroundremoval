#pragma once

#include <sched.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <set>
#include <string>
#include <utility>

class CpuAffinity {
public:
    explicit CpuAffinity(int threads)
    {
        if (threads <= 0 || sched_getaffinity(0, sizeof(original), &original) != 0)
            return;

        std::array<long, CPU_SETSIZE> maximum_frequencies{};
        long slowest = 0, fastest = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &original))
                continue;
            auto &frequency = maximum_frequencies[cpu];
            std::ifstream file(cpu_path(cpu) + "/cpufreq/cpuinfo_max_freq");
            if (!(file >> frequency) || frequency <= 0)
                return;
            slowest = slowest == 0 ? frequency : std::min(slowest, frequency);
            fastest = std::max(fastest, frequency);
        }
        // Leave ordinary boost differences to the scheduler. A large split indicates two CPU classes.
        if (slowest == 0 || fastest < slowest * 1.25)
            return;

        cpu_set_t preferred;
        CPU_ZERO(&preferred);
        std::set<std::string> cores;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (maximum_frequencies[cpu] < fastest * 0.95)
                continue;
            std::ifstream file(cpu_path(cpu) + "/topology/thread_siblings_list");
            std::string siblings;
            if (!(file >> siblings))
                return;
            cores.insert(std::move(siblings));
            CPU_SET(cpu, &preferred);
        }
        if (cores.size() >= static_cast<size_t>(threads))
            active = sched_setaffinity(0, sizeof(preferred), &preferred) == 0;
    }

    ~CpuAffinity()
    {
        if (active)
            sched_setaffinity(0, sizeof(original), &original);
    }

    CpuAffinity(const CpuAffinity &) = delete;
    CpuAffinity &operator=(const CpuAffinity &) = delete;

private:
    static std::string cpu_path(int cpu)
    {
        return "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
    }

    cpu_set_t original{};
    bool active = false;
};
