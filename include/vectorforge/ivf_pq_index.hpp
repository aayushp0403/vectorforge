#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "vectorforge/kmeans.hpp"
#include "vectorforge/quant_common.hpp"
#include "vectorforge/tombstones.hpp"

namespace vectorforge {

class IvfPqIndex {
public:
    static constexpr std::uint32_t kTypeId = 5;

    IvfPqIndex(std::size_t dim, Metric metric, std::size_t nlist, std::size_t m,
               std::uint32_t seed = 42)
        : dim_(dim), metric_(metric), nlist_(nlist), m_(m), rng_(seed) {
        if (dim == 0 || nlist == 0 || m == 0 || dim % m != 0) {
            throw std::invalid_argument("invalid IVF-PQ parameters");
        }
        sub_ = dim / m;
    }

    std::size_t dim() const { return dim_; }

    std::size_t size() const { return size_; }

    bool remove(std::uint32_t id) { return tombstones_.remove(id); }

    bool is_deleted(std::uint32_t id) const { return tombstones_.contains(id); }

    std::size_t deleted_count() const { return tombstones_.count(); }

    std::size_t active_size() const { return size() - deleted_count(); }

    std::size_t memory_bytes() const {
        return size_ * (m_ + sizeof(std::uint32_t) + 1) +
               (centroids_.size() + codebooks_.size()) * sizeof(float);
    }

    void train(std::span<const float> data, std::size_t max_samples = 20000) {
        if (size_ != 0) {
            throw std::logic_error("cannot retrain a filled index");
        }
        const std::size_t count = data.size() / dim_;
        if (data.size() % dim_ != 0 || count < std::max(nlist_, kCodes)) {
            throw std::invalid_argument("not enough training data");
        }

        std::vector<std::size_t> order(count);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::shuffle(order.begin(), order.end(), rng_);
        const std::size_t samples =
            std::min(count, std::max({max_samples, nlist_, kCodes}));

        std::vector<float> sample;
        sample.reserve(samples * dim_);
        for (std::size_t i = 0; i < samples; ++i) {
            const auto row = prepare_vector(metric_, data.subspan(order[i] * dim_, dim_));
            sample.insert(sample.end(), row.begin(), row.end());
        }
        centroids_ = kmeans(sample, dim_, nlist_, rng_, metric_);

        for (std::size_t i = 0; i < samples; ++i) {
            const std::span<float> row(sample.data() + i * dim_, dim_);
            const float* centroid =
                centroids_.data() + nearest_row(centroids_, row, metric_) * dim_;
            for (std::size_t d = 0; d < dim_; ++d) {
                row[d] -= centroid[d];
            }
        }

        codebooks_.clear();
        std::vector<float> part(samples * sub_);
        for (std::size_t s = 0; s < m_; ++s) {
            for (std::size_t i = 0; i < samples; ++i) {
                std::copy_n(sample.begin() + i * dim_ + s * sub_, sub_, part.begin() + i * sub_);
            }
            const auto book = kmeans(part, sub_, kCodes, rng_);
            codebooks_.insert(codebooks_.end(), book.begin(), book.end());
        }
        lists_.assign(nlist_, {});
    }

    std::uint32_t add(std::span<const float> vector) {
        check_ready(vector);
        const auto id = static_cast<std::uint32_t>(size_);
        auto residual = prepare_vector(metric_, vector);
        const std::size_t cell = nearest_row(centroids_, residual, metric_);
        for (std::size_t d = 0; d < dim_; ++d) {
            residual[d] -= centroids_[cell * dim_ + d];
        }

        List& list = lists_[cell];
        list.ids.push_back(id);
        for (std::size_t s = 0; s < m_; ++s) {
            const std::span<const float> part(residual.data() + s * sub_, sub_);
            list.codes.push_back(static_cast<std::uint8_t>(nearest_row(book(s), part)));
        }
        tombstones_.append();
        ++size_;
        return id;
    }

    std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                                 std::size_t nprobe) const {
        check_ready(query);
        if (active_size() == 0) {
            return {};
        }
        const auto prepared = prepare_vector(metric_, query);
        const bool l2 = metric_ == Metric::L2;
        const bool pruned = tombstones_.count() > 0;

        std::vector<Neighbor> cells(nlist_);
        for (std::size_t c = 0; c < nlist_; ++c) {
            const std::span<const float> centroid(centroids_.data() + c * dim_, dim_);
            cells[c] = {static_cast<std::uint32_t>(c),
                        prepared_distance(metric_, prepared, centroid)};
        }
        const std::size_t probes = std::clamp<std::size_t>(nprobe, 1, nlist_);
        std::partial_sort(cells.begin(), cells.begin() + probes, cells.end(), Closer{});

        std::vector<float> table(m_ * kCodes);
        if (!l2) {
            fill_table(prepared, table, false);
        }

        TopK top(k);
        std::vector<float> residual(dim_);
        for (std::size_t p = 0; p < probes; ++p) {
            const std::size_t cell = cells[p].id;
            const List& list = lists_[cell];
            if (list.ids.empty()) {
                continue;
            }

            float base = 0.0f;
            const std::span<const float> centroid(centroids_.data() + cell * dim_, dim_);
            if (l2) {
                for (std::size_t d = 0; d < dim_; ++d) {
                    residual[d] = prepared[d] - centroid[d];
                }
                fill_table(residual, table, true);
            } else {
                base = (metric_ == Metric::Cosine ? 1.0f : 0.0f) - dot(prepared, centroid);
            }

            for (std::size_t i = 0; i < list.ids.size(); ++i) {
                if (pruned && tombstones_.test(list.ids[i])) {
                    continue;
                }
                const std::uint8_t* code = list.codes.data() + i * m_;
                float total = base;
                for (std::size_t s = 0; s < m_; ++s) {
                    total += table[s * kCodes + code[s]];
                }
                top.push(list.ids[i], total);
            }
        }
        return top.take();
    }

    bool valid() const {
        if (dim_ == 0 || nlist_ == 0 || m_ == 0 || dim_ % m_ != 0 || sub_ != dim_ / m_ ||
            !valid_metric(metric_) || !tombstones_.valid(size_)) {
            return false;
        }
        if (codebooks_.empty()) {
            return centroids_.empty() && lists_.empty() && size_ == 0;
        }
        if (centroids_.size() % dim_ != 0 || centroids_.size() / dim_ != nlist_ ||
            codebooks_.size() % kCodes != 0 || codebooks_.size() / kCodes != dim_ ||
            lists_.size() != nlist_) {
            return false;
        }
        std::size_t total = 0;
        for (const List& list : lists_) {
            if (list.codes.size() % m_ != 0 || list.codes.size() / m_ != list.ids.size()) {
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
        archive(dim_, metric_, nlist_, m_, sub_, size_, centroids_, codebooks_, lists_,
                tombstones_);
    }

private:
    static constexpr std::size_t kCodes = 256;

    struct List {
        std::vector<std::uint32_t> ids;
        std::vector<std::uint8_t> codes;

        template <class Archive>
        void serialize(Archive& archive) {
            archive(ids, codes);
        }
    };

    std::span<const float> book(std::size_t s) const {
        return {codebooks_.data() + s * kCodes * sub_, kCodes * sub_};
    }

    void fill_table(const std::vector<float>& vector, std::vector<float>& table, bool l2) const {
        const float* word = codebooks_.data();
        float* entry = table.data();
        for (std::size_t s = 0; s < m_; ++s) {
            const float* part = vector.data() + s * sub_;
            for (std::size_t c = 0; c < kCodes; ++c, word += sub_) {
                float sum = 0.0f;
                if (l2) {
                    for (std::size_t d = 0; d < sub_; ++d) {
                        const float diff = part[d] - word[d];
                        sum += diff * diff;
                    }
                } else {
                    for (std::size_t d = 0; d < sub_; ++d) {
                        sum -= part[d] * word[d];
                    }
                }
                *entry++ = sum;
            }
        }
    }

    void check_ready(std::span<const float> vector) const {
        if (codebooks_.empty()) {
            throw std::logic_error("index is not trained");
        }
        if (vector.size() != dim_) {
            throw std::invalid_argument("dimension mismatch");
        }
    }

    std::size_t dim_;
    Metric metric_;
    std::size_t nlist_;
    std::size_t m_;
    std::size_t sub_ = 0;
    std::mt19937 rng_;
    std::size_t size_ = 0;
    std::vector<float> centroids_;
    std::vector<float> codebooks_;
    std::vector<List> lists_;
    Tombstones tombstones_;
};

}