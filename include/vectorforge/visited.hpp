#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vectorforge {

class VisitedSet {
public:
    void reset(std::size_t size) {
        if (marks_.size() < size) {
            marks_.resize(size, 0);
        }
        if (++tag_ == 0) {
            std::fill(marks_.begin(), marks_.end(), 0);
            tag_ = 1;
        }
    }

    bool insert(std::uint32_t id) {
        if (marks_[id] == tag_) {
            return false;
        }
        marks_[id] = tag_;
        return true;
    }

private:
    std::vector<std::uint32_t> marks_;
    std::uint32_t tag_ = 0;
};

inline VisitedSet& thread_visited(std::size_t size) {
    thread_local VisitedSet visited;
    visited.reset(size);
    return visited;
}

}