#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <span>
#include <vector>

#include "vectorforge/distance.hpp"
#include "vectorforge/neighbor.hpp"

namespace vectorforge {

inline std::vector<float> prepare_vector(Metric metric, std::span<const float> vector) {
    std::vector<float> result(vector.begin(), vector.end());
    if (metric == Metric::Cosine) {
        const float norm = std::sqrt(dot(result, result));
        if (norm > 0.0f) {
            for (float& x : result) {
                x /= norm;
            }
        }
    }
    return result;
}

class TopK {
public:
    explicit TopK(std::size_t k) : k_(k) {}

    void push(std::uint32_t id, float distance) {
        const Neighbor candidate{id, distance};
        if (heap_.size() < k_) {
            heap_.push(candidate);
        } else if (k_ > 0 && Closer{}(candidate, heap_.top())) {
            heap_.pop();
            heap_.push(candidate);
        }
    }

    std::vector<Neighbor> take() {
        std::vector<Neighbor> result(heap_.size());
        for (std::size_t i = result.size(); i > 0; --i) {
            result[i - 1] = heap_.top();
            heap_.pop();
        }
        return result;
    }

private:
    std::size_t k_;
    std::priority_queue<Neighbor, std::vector<Neighbor>, Closer> heap_;
};

inline std::vector<Neighbor> rerank(Metric metric, std::span<const float> query,
                                    const std::vector<Neighbor>& candidates,
                                    std::span<const float> data, std::size_t k) {
    TopK top(k);
    for (const Neighbor& candidate : candidates) {
        const auto row = data.subspan(candidate.id * query.size(), query.size());
        top.push(candidate.id, distance(metric, query, row));
    }
    return top.take();
}

}