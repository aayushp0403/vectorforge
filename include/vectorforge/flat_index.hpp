#pragma once

#include <cstddef>
#include <cstdint>
#include <queue>
#include <span>
#include <stdexcept>
#include <vector>

#include "vectorforge/distance.hpp"
#include "vectorforge/neighbor.hpp"
#include "vectorforge/aligned.hpp"
#include "vectorforge/bitset.hpp"
#include "vectorforge/quant_common.hpp"

namespace vectorforge {

class FlatIndex {
public:
    FlatIndex(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
        if (dim == 0) {
            throw std::invalid_argument("dim must be positive");
        }
    }

    std::uint32_t add(std::span<const float> vector) {
        check_dim(vector);
        const auto id = static_cast<std::uint32_t>(size());
        data_.insert(data_.end(), vector.begin(), vector.end());
        return id;
    }

    std::size_t size() const { return data_.size() / dim_; }

    std::vector<Neighbor> search(std::span<const float> query, std::size_t k) const {
        check_dim(query);
        if (k == 0) {
            return {};
        }

        const Closer closer;
        std::priority_queue<Neighbor, std::vector<Neighbor>, Closer> heap;
        for (std::size_t i = 0; i < size(); ++i) {
            const std::span<const float> row(data_.data() + i * dim_, dim_);
            const Neighbor candidate{static_cast<std::uint32_t>(i), distance(metric_, query, row)};
            if (heap.size() < k) {
                heap.push(candidate);
            } else if (closer(candidate, heap.top())) {
                heap.pop();
                heap.push(candidate);
            }
        }

        std::vector<Neighbor> result(heap.size());
        for (std::size_t i = result.size(); i > 0; --i) {
            result[i - 1] = heap.top();
            heap.pop();
        }
        return result;
    }

    static constexpr std::uint32_t kTypeId = 1;

    template <class Archive>
    void serialize(Archive& archive) {
        archive(dim_, metric_, data_);
    }

    std::vector<Neighbor> search_filtered(std::span<const float> query, std::size_t k,
                                          const Bitset& filter) const {
        check_dim(query);
        if (filter.size() != size()) {
            throw std::invalid_argument("filter size mismatch");
        }
        TopK top(k);
        for (std::size_t i = 0; i < size(); ++i) {
            if (filter.test(i)) {
                const std::span<const float> row(data_.data() + i * dim_, dim_);
                top.push(static_cast<std::uint32_t>(i), distance(metric_, query, row));
            }
        }
        return top.take();
    }
    
private:
    void check_dim(std::span<const float> vector) const {
        if (vector.size() != dim_) {
            throw std::invalid_argument("dimension mismatch");
        }
    }

    std::size_t dim_;
    Metric metric_;
    AlignedVector data_;
};

}