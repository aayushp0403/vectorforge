#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vectorforge {

class Tombstones {
public:
    void append() { deleted_.push_back(0); }

    bool remove(std::uint32_t id) {
        check(id);
        if (deleted_[id] != 0) {
            return false;
        }
        deleted_[id] = 1;
        ++count_;
        return true;
    }

    bool contains(std::uint32_t id) const {
        check(id);
        return deleted_[id] != 0;
    }

    bool test(std::size_t id) const { return deleted_[id] != 0; }

    std::size_t count() const { return count_; }

    bool valid(std::size_t size) const {
        return deleted_.size() == size &&
               std::all_of(deleted_.begin(), deleted_.end(),
                           [](std::uint8_t value) { return value <= 1; });
    }

    template <class Archive>
    void serialize(Archive& archive) {
        archive(deleted_);
        count_ = static_cast<std::size_t>(
            std::count(deleted_.begin(), deleted_.end(), std::uint8_t{1}));
    }

private:
    void check(std::uint32_t id) const {
        if (id >= deleted_.size()) {
            throw std::out_of_range("id out of range");
        }
    }

    std::vector<std::uint8_t> deleted_;
    std::size_t count_ = 0;
};

}