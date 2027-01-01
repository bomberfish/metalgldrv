#pragma once
#include <algorithm>
#include <utility>
#include <string>
#include <map>
#include <cstdint>
#include <vector>

namespace mgl {

// Metal reports completion intervals from several callback threads. Count
// overlapping GPU time once, even when callbacks arrive in reverse order.
struct GpuTiming {
    std::vector<std::pair<double, double>> intervals;
    double tess[2] = {};  // classic queue prepass and render time

    void record(double start, double end) {
        if (start > 0 && end > start) intervals.emplace_back(start, end);
    }

    double busySeconds() {
        std::sort(intervals.begin(), intervals.end());
        double until = 0, sum = 0;
        for (auto [start, end] : intervals) {
            if (end <= until) continue;
            sum += end - std::max(until, start);
            until = end;
        }
        return sum;
    }
};

// Pass profiling is optional. Charge an overlap to the earlier pass, since
// a later pass can include time waiting on its leading barrier. Tessellation
// pre-passes can execute concurrently and are measured separately.
struct PassTiming {
    struct Sample {
        double start, end;
        std::string label;
    };
    std::vector<Sample> samples;
    using Totals = std::map<std::string, std::pair<double, uint64_t>>;
    Totals totals() {
        std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) {
            if (a.start != b.start) return a.start < b.start;
            return a.end < b.end;
        });
        Totals result;
        double until = 0;
        for (auto& s : samples) {
            auto& [time, count] = result[s.label];
            ++count;
            if (s.end <= until) continue;
            time += s.end - std::max(s.start, until);
            until = s.end;
        }
        return result;
    }
};

}  // namespace mgl
