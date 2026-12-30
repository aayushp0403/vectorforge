#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "vectorforge/distance.hpp"
#include "vectorforge/neighbor.hpp"
#include "vectorforge/aligned.hpp"
#include "vectorforge/bitset.hpp"
#include "vectorforge/quant_common.hpp"

namespace vectorforge {

class IvfFlatIndex {
public:
    IvfFlatIndex(std::size_t dim, Metric metric, std::size_t nlist, std::uint32_t seed = 42)
        : dim_(dim), metric_(metric), nlist_(nlist), rng_(seed) {
        if (dim == 0 || nlist == 0) {
            throw std::invalid_argument("invalid IVF parameters");
        }
    }

    std::size_t size() const { return size_; }

    bool trained() const { return !centroids_.empty(); }

    void train(std::span<const float> data, std::size_t iterations = 20) {
        if (size_ != 0) {
            throw std::logic_error("cannot retrain a filled index");
        }
        if (data.size() % dim_ != 0 || data.size() / dim_ < nlist_) {
            throw std::invalid_argument("not enough training data");
        }

        const std::size_t count = data.size() / dim_;
        std::vector<std::vector<float>> points;
        points.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            points.push_back(prepare(data.subspan(i * dim_, dim_)));
        }

        initialize_centroids(points);

        std::vector<std::size_t> assignment(count, nlist_);
        std::uniform_int_distribution<std::size_t> pick(0, count - 1);
        for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
            bool changed = false;
            for (std::size_t i = 0; i < count; ++i) {
                const std::size_t nearest = nearest_centroid(points[i]);
                changed = changed || nearest != assignment[i];
                assignment[i] = nearest;
            }
            if (!changed) {
                break;
            }

            std::vector<std::vector<float>> sums(nlist_, std::vector<float>(dim_, 0.0f));
            std::vector<std::size_t> sizes(nlist_, 0);
            for (std::size_t i = 0; i < count; ++i) {
                ++sizes[assignment[i]];
                for (std::size_t d = 0; d < dim_; ++d) {
                    sums[assignment[i]][d] += points[i][d];
                }
            }
            for (std::size_t c = 0; c < nlist_; ++c) {
                if (sizes[c] == 0) {
                    centroids_[c] = points[pick(rng_)];
                    continue;
                }
                for (float& x : sums[c]) {
                    x /= static_cast<float>(sizes[c]);
                }
                centroids_[c] = prepare(sums[c]);
            }
        }

        lists_.assign(nlist_, {});
    }

    std::uint32_t add(std::span<const float> vector) {
        check_ready(vector);
        const auto id = static_cast<std::uint32_t>(size_);
        List& list = lists_[nearest_centroid(prepare(vector))];
        list.ids.push_back(id);
        list.data.insert(list.data.end(), vector.begin(), vector.end());
        ++size_;
        return id;
    }

    std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                                 std::size_t nprobe) const {
        check_ready(query);
        if (k == 0 || size_ == 0) {
            return {};
        }

        const auto prepared = prepare(query);
        std::vector<Neighbor> order;
        order.reserve(nlist_);
        for (std::size_t c = 0; c < nlist_; ++c) {
            const float score = metric_ == Metric::InnerProduct
                                    ? -dot(prepared, centroids_[c])
                                    : l2_squared(prepared, centroids_[c]);
            order.push_back({static_cast<std::uint32_t>(c), score});
        }
        const std::size_t probes = std::clamp<std::size_t>(nprobe, 1, nlist_);
        std::partial_sort(order.begin(), order.begin() + probes, order.end(), Closer{});

        std::vector<Neighbor> candidates;
        for (std::size_t p = 0; p < probes; ++p) {
            const List& list = lists_[order[p].id];
            for (std::size_t i = 0; i < list.ids.size(); ++i) {
                const std::span<const float> row(list.data.data() + i * dim_, dim_);
                candidates.push_back({list.ids[i], distance(metric_, query, row)});
            }
        }
        const std::size_t count = std::min(k, candidates.size());
        std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                          Closer{});
    
        return std::vector<Neighbor>(candidates.begin(), candidates.begin() + count);
    }

    static constexpr std::uint32_t kTypeId = 3;

    template <class Archive>
    void serialize(Archive& archive) {
        archive(dim_, metric_, nlist_, size_, centroids_, lists_);
    }

    std::vector<Neighbor> search_filtered(std::span<const float> query, std::size_t k,
                                          std::size_t nprobe, const Bitset& filter) const {
        check_ready(query);
        if (filter.size() != size_) {
            throw std::invalid_argument("filter size mismatch");
        }

        const auto prepared = prepare(query);
        std::vector<Neighbor> order;
        order.reserve(nlist_);
        for (std::size_t c = 0; c < nlist_; ++c) {
            const float score = metric_ == Metric::InnerProduct
                                    ? -dot(prepared, centroids_[c])
                                    : l2_squared(prepared, centroids_[c]);
            order.push_back({static_cast<std::uint32_t>(c), score});
        }
        const std::size_t probes = std::clamp<std::size_t>(nprobe, 1, nlist_);
        std::partial_sort(order.begin(), order.begin() + probes, order.end(), Closer{});

        TopK top(k);
        for (std::size_t p = 0; p < probes; ++p) {
            const List& list = lists_[order[p].id];
            for (std::size_t i = 0; i < list.ids.size(); ++i) {
                if (filter.test(list.ids[i])) {
                    const std::span<const float> row(list.data.data() + i * dim_, dim_);
                    top.push(list.ids[i], distance(metric_, query, row));
                }
            }
        }
        return top.take();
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

    std::vector<float> prepare(std::span<const float> vector) const {
        std::vector<float> result(vector.begin(), vector.end());
        if (metric_ == Metric::Cosine) {
            const float norm = std::sqrt(dot(result, result));
            if (norm > 0.0f) {
                for (float& x : result) {
                    x /= norm;
                }
            }
        }
        return result;
    }

    void initialize_centroids(const std::vector<std::vector<float>>& points) {
        std::uniform_int_distribution<std::size_t> pick(0, points.size() - 1);
        centroids_.assign(1, points[pick(rng_)]);
        std::vector<float> nearest(points.size(), std::numeric_limits<float>::max());

        while (centroids_.size() < nlist_) {
            double total = 0.0;
            for (std::size_t i = 0; i < points.size(); ++i) {
                nearest[i] = std::min(nearest[i], l2_squared(points[i], centroids_.back()));
                total += nearest[i];
            }
            if (total == 0.0) {
                centroids_.push_back(points[pick(rng_)]);
                continue;
            }
            std::discrete_distribution<std::size_t> weighted(nearest.begin(), nearest.end());
            centroids_.push_back(points[weighted(rng_)]);
        }
    }

    std::size_t nearest_centroid(std::span<const float> vector) const {
        std::size_t best = 0;
        float best_distance = std::numeric_limits<float>::max();
        for (std::size_t c = 0; c < centroids_.size(); ++c) {
            const float d = l2_squared(vector, centroids_[c]);
            if (d < best_distance) {
                best = c;
                best_distance = d;
            }
        }
        return best;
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
    std::vector<std::vector<float>> centroids_;
    std::vector<List> lists_;
};

}