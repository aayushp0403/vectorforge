#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "vectorforge/aligned.hpp"
#include "vectorforge/bitset.hpp"
#include "vectorforge/distance.hpp"
#include "vectorforge/kmeans.hpp"
#include "vectorforge/neighbor.hpp"
#include "vectorforge/quant_common.hpp"
#include "vectorforge/tombstones.hpp"
#include "vectorforge/trace.hpp"

namespace vectorforge {

class IvfFlatIndex {
public:
    static constexpr std::uint32_t kTypeId = 3;

    IvfFlatIndex(std::size_t dim, Metric metric, std::size_t nlist, std::uint32_t seed = 42)
        : dim_(dim), metric_(metric), nlist_(nlist), rng_(seed) {
        if (dim == 0 || nlist == 0) {
            throw std::invalid_argument("invalid IVF parameters");
        }
    }

    std::size_t dim() const { return dim_; }

    std::size_t size() const { return size_; }

    bool remove(std::uint32_t id) { return tombstones_.remove(id); }

    bool is_deleted(std::uint32_t id) const { return tombstones_.contains(id); }

    std::size_t deleted_count() const { return tombstones_.count(); }

    std::size_t active_size() const { return size() - deleted_count(); }

    bool trained() const { return !centroids_.empty(); }

    void train(std::span<const float> data, std::size_t iterations = 20) {
        if (size_ != 0) {
            throw std::logic_error("cannot retrain a filled index");
        }
        if (data.size() % dim_ != 0 || data.size() / dim_ < nlist_) {
            throw std::invalid_argument("not enough training data");
        }

        std::vector<float> points;
        points.reserve(data.size());
        for (std::size_t i = 0; i < data.size(); i += dim_) {
            const auto row = prepare_vector(metric_, data.subspan(i, dim_));
            points.insert(points.end(), row.begin(), row.end());
        }
        centroids_ = kmeans(points, dim_, nlist_, rng_, metric_, iterations);
        lists_.assign(nlist_, {});
    }

    std::uint32_t add(std::span<const float> vector) {
        check_ready(vector);
        const auto id = static_cast<std::uint32_t>(size_);
        const auto prepared = prepare_vector(metric_, vector);
        List& list = lists_[nearest_row(centroids_, prepared, metric_)];
        list.ids.push_back(id);
        list.data.insert(list.data.end(), prepared.begin(), prepared.end());
        tombstones_.append();
        ++size_;
        return id;
    }

    std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                                 std::size_t nprobe) const {
        check_ready(query);
        return scan(query, k, nprobe, nullptr);
    }

    std::vector<Neighbor> search_filtered(std::span<const float> query, std::size_t k,
                                          std::size_t nprobe, const Bitset& filter) const {
        check_ready(query);
        if (filter.size() != size_) {
            throw std::invalid_argument("filter size mismatch");
        }
        return scan(query, k, nprobe, &filter);
    }

    bool valid() const {
        if (dim_ == 0 || nlist_ == 0 || !valid_metric(metric_) || !tombstones_.valid(size_)) {
            return false;
        }
        if (centroids_.empty()) {
            return lists_.empty() && size_ == 0;
        }
        if (centroids_.size() % dim_ != 0 || centroids_.size() / dim_ != nlist_ ||
            lists_.size() != nlist_) {
            return false;
        }
        std::size_t total = 0;
        for (const List& list : lists_) {
            if (list.data.size() % dim_ != 0 || list.data.size() / dim_ != list.ids.size()) {
                return false;
            }
            for (const std::uint32_t id : list.ids) {
                if (id >= size_) {
                    return false;
                }
            }
            total += list.ids.size();
        }
        return total == size_;
    }

    template <class Archive>
    void serialize(Archive& archive) {
        archive(dim_, metric_, nlist_, size_, centroids_, lists_, tombstones_);
    }
    std::size_t nlist() const { return nlist_; }

    const std::vector<float>& centroids_flat() const { return centroids_; }

    const std::vector<std::uint32_t>& list_ids(std::size_t cell) const {
        return lists_.at(cell).ids;
    }

    IvfTrace search_trace(std::span<const float> query, std::size_t k,
                          std::size_t nprobe) const {
        check_ready(query);
        IvfTrace trace;
        if (k == 0 || active_size() == 0) {
            return trace;
        }
        const auto prepared = prepare_vector(metric_, query);
        std::vector<Neighbor> order(nlist_);
        for (std::size_t c = 0; c < nlist_; ++c) {
            const std::span<const float> centroid(centroids_.data() + c * dim_, dim_);
            order[c] = {static_cast<std::uint32_t>(c),
                        prepared_distance(metric_, prepared, centroid)};
        }
        trace.distance_evals = nlist_;
        const std::size_t probes = std::clamp<std::size_t>(nprobe, 1, nlist_);
        std::partial_sort(order.begin(), order.begin() + probes, order.end(), Closer{});
        trace.probed_cells.assign(order.begin(), order.begin() + probes);

        TopK top(k);
        for (const Neighbor& cell : trace.probed_cells) {
            const List& list = lists_[cell.id];
            for (std::size_t i = 0; i < list.ids.size(); ++i) {
                const std::uint32_t id = list.ids[i];
                if (tombstones_.test(id)) {
                    continue;
                }
                const std::span<const float> row(list.data.data() + i * dim_, dim_);
                top.push(id, prepared_distance(metric_, prepared, row));
                trace.scanned_ids.push_back(id);
                ++trace.distance_evals;
            }
        }
        trace.results = top.take();
        return trace;
    }
private:
    struct List {
        std::vector<std::uint32_t> ids;
        AlignedVector data;

        template <class Archive>
        void serialize(Archive& archive) {
            archive(ids, data);
        }
    };

    std::vector<Neighbor> scan(std::span<const float> query, std::size_t k, std::size_t nprobe,
                               const Bitset* filter) const {
        if (active_size() == 0) {
            return {};
        }
        const auto prepared = prepare_vector(metric_, query);
        std::vector<Neighbor> order(nlist_);
        for (std::size_t c = 0; c < nlist_; ++c) {
            const std::span<const float> centroid(centroids_.data() + c * dim_, dim_);
            order[c] = {static_cast<std::uint32_t>(c),
                        prepared_distance(metric_, prepared, centroid)};
        }
        const std::size_t probes = std::clamp<std::size_t>(nprobe, 1, nlist_);
        std::partial_sort(order.begin(), order.begin() + probes, order.end(), Closer{});

        const bool pruned = tombstones_.count() > 0;
        TopK top(k);
        for (std::size_t p = 0; p < probes; ++p) {
            const List& list = lists_[order[p].id];
            for (std::size_t i = 0; i < list.ids.size(); ++i) {
                const std::uint32_t id = list.ids[i];
                if ((pruned && tombstones_.test(id)) ||
                    (filter != nullptr && !filter->test(id))) {
                    continue;
                }
                const std::span<const float> row(list.data.data() + i * dim_, dim_);
                top.push(id, prepared_distance(metric_, prepared, row));
            }
        }
        return top.take();
    }

    void check_ready(std::span<const float> vector) const {
        if (!trained()) {
            throw std::logic_error("index is not trained");
        }
        if (vector.size() != dim_) {
            throw std::invalid_argument("dimension mismatch");
        }
    }

    std::size_t dim_;
    Metric metric_;
    std::size_t nlist_;
    std::mt19937 rng_;
    std::size_t size_ = 0;
    std::vector<float> centroids_;
    std::vector<List> lists_;
    Tombstones tombstones_;
};

}