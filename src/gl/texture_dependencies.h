#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace mgl {

// Root texture addresses used since the last cross-queue wait. A reused
// address adds a wait. Never retain or dereference a recorded address.
// A long run without tessellation can see arbitrarily many textures, so
// fall back to a conservative dependency once the small set fills.
class TextureDependencies {
public:
    void record(uintptr_t address) {
        if (!address || all_) return;
        if (entries_.size() >= 128) {
            all_ = true;
            return;
        }
        if (!contains(address)) entries_.push_back(address);
    }
    bool contains(uintptr_t address) const {
        return address && (all_ || std::find(entries_.begin(), entries_.end(), address) != entries_.end());
    }
    bool all() const { return all_; }
    void clear() {
        entries_.clear();
        all_ = false;
    }

private:
    std::vector<uintptr_t> entries_;
    bool all_ = false;
};

}  // namespace mgl
