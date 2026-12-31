#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "vectorforge/aligned.hpp"
#include "vectorforge/bitset.hpp"
#include "vectorforge/distance.hpp"
#include "vectorforge/neighbor.hpp"
#include "vectorforge/quant_common.hpp"
#include "vectorforge/tombstones.hpp"

namespace vectorforge {

class FlatIndex {
public:
    static constexpr std::uint32_t kTypeId = 1;

    FlatIndex(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
        if (dim == 0) {
            throw std::invalid_argument("dim must be positive");
        }
    }

    std::uint32_t add(std::span<const float> vector) {
        check_dim(vector);
        const auto id = static_cast<std::uint32_t>(size());
        const auto prepared = prepare_vector(metric_, vector);
        data_.insert(data_.end(), prepared.begin(), prepared.end());
        tombstones_.append();
        return id;
    }

    bool remove(std::uint32_t id) { return tombstones_.remove(id); }

    bool is_deleted(std::uint32_t id) const { return tombstones_.contains(id); }

    std::size_t deleted_count() const { return tombstones_.count(); }

    std::size_t active_size() const { return size() - deleted_count(); }

    std::size_t dim() const { return dim_; }

    std::size_t size() const { return data_.size() / dim_; }

    std::vector<Neighbor> search(std::span<const float> query, std::size_t k) const {
        check_dim(query);
        return scan(query, k, nullptr);
    }

    std::vector<Neighbor> search_filtered(std::span<const float> query, std::size_t k,
                                          const Bitset& filter) const {
        check_dim(query);
        if (filter.size() != size()) {
            throw std::invalid_argument("filter size mismatch");
        }
        return scan(query, k, &filter);
    }

    bool valid() const {
        return dim_ > 0 && valid_metric(metric_) && data_.size() % dim_ == 0 &&
               tombstones_.valid(size());
    }

    template <class Archive>
    void serialize(Archive& archive) {
        archive(dim_, metric_, data_, tombstones_);
    }

private:
    std::vector<Neighbor> scan(std::span<const float> query, std::size_t k,
                               const Bitset* filter) const {
        if (active_size() == 0) {
            return {};
        }
        const auto prepared = prepare_vector(metric_, query);
        const bool pruned = tombstones_.count() > 0;
        TopK top(k);
        for (std::size_t i = 0; i < size(); ++i) {
            if ((pruned && tombstones_.test(i)) || (filter != nullptr && !filter->test(i))) {
                continue;
            }
            const std::span<const float> row(data_.data() + i * dim_, dim_);
            top.push(static_cast<std::uint32_t>(i), prepared_distance(metric_, prepared, row));
        }
        return top.take();
    }

    void check_dim(std::span<const float> vector) const {
        if (vector.size() != dim_) {
            throw std::invalid_argument("dimension mismatch");
        }
    }

    std::size_t dim_;
    Metric metric_;
    AlignedVector data_;
    Tombstones tombstones_;
};

}