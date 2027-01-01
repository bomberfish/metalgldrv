#pragma once
#include <cstdint>
#include <set>

namespace mgl {

// Protected by the device lock. Contexts reserve before recording, so another
// context can finish any number of frames while an older reservation is idle.
// Store the holes in the completion history, bounded by outstanding work.
class CommandSerials {
public:
    uint64_t reserve() {
        pending_.insert(pending_.end(), next_);
        return next_++;
    }
    void complete(uint64_t serial) { pending_.erase(serial); }
    uint64_t next() const { return next_; }
    uint64_t watermark() const { return (pending_.empty() ? next_ : *pending_.begin()) - 1; }
    uint64_t completedAbove() const { return next_ - 1 - watermark() - pending_.size(); }
    bool isComplete(uint64_t serial) const {
        return serial < next_ && (serial <= watermark() || !pending_.contains(serial));
    }

private:
    uint64_t next_ = 1;
    std::set<uint64_t> pending_;
};

}  // namespace mgl
