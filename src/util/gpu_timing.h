#pragma once
#include <algorithm>
#include <utility>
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

}  // namespace mgl
