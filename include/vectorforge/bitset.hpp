#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vectorforge {

class Bitset {
public:
    explicit Bitset(std::size_t size) : size_(size), words_((size + 63) / 64, 0) {}

    std::size_t size() const { return size_; }

    void set(std::size_t i) { words_[i / 64] |= std::uint64_t{1} << (i % 64); }

    bool test(std::size_t i) const { return (words_[i / 64] >> (i % 64)) & 1; }

    std::size_t count() const {
        std::size_t total = 0;
        for (const std::uint64_t word : words_) {
            total += static_cast<std::size_t>(std::popcount(word));
        }
        return total;
    }

private:
    std::size_t size_;
    std::vector<std::uint64_t> words_;
};

}