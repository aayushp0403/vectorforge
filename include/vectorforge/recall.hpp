#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "vectorforge/neighbor.hpp"

namespace vectorforge {

inline double recall_at_k(const std::vector<std::vector<Neighbor>>& truth,
                          const std::vector<std::vector<Neighbor>>& results,
                          std::size_t k) {
    if (truth.size() != results.size()) {
        throw std::invalid_argument("query count mismatch");
    }

    std::size_t hits = 0;
    std::size_t total = 0;
    for (std::size_t q = 0; q < truth.size(); ++q) {
        const std::size_t expected = std::min(k, truth[q].size());
        const std::size_t returned = std::min(k, results[q].size());
        total += expected;
        for (std::size_t i = 0; i < expected; ++i) {
            for (std::size_t j = 0; j < returned; ++j) {
                if (truth[q][i].id == results[q][j].id) {
                    ++hits;
                    break;
                }
            }
        }
    }
    return total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
}

}