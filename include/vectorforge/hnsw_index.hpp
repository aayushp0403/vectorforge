#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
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

class HnswIndex {
public:
    HnswIndex(std::size_t dim, Metric metric, std::size_t m = 16,
              std::size_t ef_construction = 200, std::uint32_t seed = 42)
        : dim_(dim), metric_(metric), m_(m), ef_construction_(ef_construction), rng_(seed) {
        if (dim == 0 || m < 2 || ef_construction == 0) {
            throw std::invalid_argument("invalid HNSW parameters");
        }
        level_multiplier_ = 1.0 / std::log(static_cast<double>(m));
    }

    std::size_t size() const { return links_.size(); }

    std::uint32_t add(std::span<const float> vector) {
        check_dim(vector);
        const auto id = static_cast<std::uint32_t>(size());
        const int level = random_level();
        data_.insert(data_.end(), vector.begin(), vector.end());
        links_.emplace_back(level + 1);

        if (id == 0) {
            entry_ = id;
            max_level_ = level;
            return id;
        }

        const auto query = row(id);
        std::vector<Neighbor> entries{{entry_, distance(metric_, query, row(entry_))}};
        for (int l = max_level_; l > level; --l) {
            entries = search_layer(query, entries, 1, l);
        }

        for (int l = std::min(level, max_level_); l >= 0; --l) {
            entries = search_layer(query, entries, ef_construction_, l);
            links_[id][l] = select_neighbors(entries, m_);
            for (const std::uint32_t other : links_[id][l]) {
                links_[other][l].push_back(id);
                if (links_[other][l].size() > max_links(l)) {
                    shrink(other, l);
                }
            }
        }

        if (level > max_level_) {
            entry_ = id;
            max_level_ = level;
        }
        return id;
    }

    std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                                 std::size_t ef_search) const {
        check_dim(query);
        if (k == 0 || size() == 0) {
            return {};
        }

        std::vector<Neighbor> entries{{entry_, distance(metric_, query, row(entry_))}};
        for (int l = max_level_; l > 0; --l) {
            entries = search_layer(query, entries, 1, l);
        }
        entries = search_layer(query, entries, std::max(ef_search, k), 0);
        if (entries.size() > k) {
            entries.resize(k); entries.shrink_to_fit();
        }
        return entries;
    }

    static constexpr std::uint32_t kTypeId = 2;

    template <class Archive>
    void serialize(Archive& archive) {
        archive(dim_, metric_, m_, ef_construction_, level_multiplier_, entry_, max_level_, data_,
                links_);
    }

    std::vector<Neighbor> search_filtered(std::span<const float> query, std::size_t k,
                                          std::size_t ef_search, const Bitset& filter,
                                          double brute_force_below = 0.05) const {
        check_dim(query);
        if (filter.size() != size()) {
            throw std::invalid_argument("filter size mismatch");
        }
        if (k == 0 || size() == 0) {
            return {};
        }

        TopK top(k);
        if (static_cast<double>(filter.count()) <=
            brute_force_below * static_cast<double>(size())) {
            for (std::uint32_t id = 0; id < size(); ++id) {
                if (filter.test(id)) {
                    top.push(id, distance(metric_, query, row(id)));
                }
            }
            return top.take();
        }

        std::vector<Neighbor> entries{{entry_, distance(metric_, query, row(entry_))}};
        for (int l = max_level_; l > 0; --l) {
            entries = search_layer(query, entries, 1, l);
        }

        const std::size_t ef = std::max(ef_search, k);
        const Closer closer;
        std::vector<bool> visited(size(), false);
        std::priority_queue<Neighbor, std::vector<Neighbor>, Farther> candidates;
        std::priority_queue<Neighbor, std::vector<Neighbor>, Closer> best;

        const auto consider = [&](const Neighbor& next) {
            if (best.size() < ef || closer(next, best.top())) {
                candidates.push(next);
                if (filter.test(next.id)) {
                    best.push(next);
                    if (best.size() > ef) {
                        best.pop();
                    }
                }
            }
        };

        visited[entries.front().id] = true;
        consider(entries.front());
        while (!candidates.empty()) {
            const Neighbor current = candidates.top();
            candidates.pop();
            if (best.size() >= ef && closer(best.top(), current)) {
                break;
            }
            for (const std::uint32_t id : links_[current.id][0]) {
                if (!visited[id]) {
                    visited[id] = true;
                    consider({id, distance(metric_, query, row(id))});
                }
            }
        }

        while (!best.empty()) {
            top.push(best.top().id, best.top().distance);
            best.pop();
        }
        return top.take();
    }

private:
    struct Farther {
        bool operator()(const Neighbor& a, const Neighbor& b) const { return Closer{}(b, a); }
    };

    std::span<const float> row(std::uint32_t id) const {
        return {data_.data() + static_cast<std::size_t>(id) * dim_, dim_};
    }

    std::size_t max_links(int level) const { return level == 0 ? 2 * m_ : m_; }

    int random_level() {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        return static_cast<int>(-std::log(1.0 - uniform(rng_)) * level_multiplier_);
    }

    std::vector<Neighbor> search_layer(std::span<const float> query,
                                       const std::vector<Neighbor>& entries, std::size_t ef,
                                       int level) const {
        const Closer closer;
        std::vector<bool> visited(size(), false);
        std::priority_queue<Neighbor, std::vector<Neighbor>, Farther> candidates;
        std::priority_queue<Neighbor, std::vector<Neighbor>, Closer> best;

        for (const Neighbor& entry : entries) {
            visited[entry.id] = true;
            candidates.push(entry);
            best.push(entry);
            if (best.size() > ef) {
                best.pop();
            }
        }

        while (!candidates.empty()) {
            const Neighbor current = candidates.top();
            candidates.pop();
            if (best.size() >= ef && closer(best.top(), current)) {
                break;
            }
            for (const std::uint32_t id : links_[current.id][level]) {
                if (visited[id]) {
                    continue;
                }
                visited[id] = true;
                const Neighbor next{id, distance(metric_, query, row(id))};
                if (best.size() < ef || closer(next, best.top())) {
                    candidates.push(next);
                    best.push(next);
                    if (best.size() > ef) {
                        best.pop();
                    }
                }
            }
        }

        std::vector<Neighbor> result(best.size());
        for (std::size_t i = result.size(); i > 0; --i) {
            result[i - 1] = best.top();
            best.pop();
        }
        return result;
    }

    std::vector<std::uint32_t> select_neighbors(const std::vector<Neighbor>& sorted,
                                                std::size_t count) const {
        std::vector<std::uint32_t> selected;
        std::vector<std::uint32_t> skipped;
        for (const Neighbor& candidate : sorted) {
            if (selected.size() == count) {
                break;
            }
            const bool diverse =
                std::all_of(selected.begin(), selected.end(), [&](std::uint32_t id) {
                    return distance(metric_, row(candidate.id), row(id)) > candidate.distance;
                });
            (diverse ? selected : skipped).push_back(candidate.id);
        }
        for (std::size_t i = 0; i < skipped.size() && selected.size() < count; ++i) {
            selected.push_back(skipped[i]);
        }
        return selected;
    }

    void shrink(std::uint32_t id, int level) {
        std::vector<Neighbor> candidates;
        candidates.reserve(links_[id][level].size());
        for (const std::uint32_t other : links_[id][level]) {
            candidates.push_back({other, distance(metric_, row(id), row(other))});
        }
        std::sort(candidates.begin(), candidates.end(), Closer{});
        links_[id][level] = select_neighbors(candidates, max_links(level));
    }

    void check_dim(std::span<const float> vector) const {
        if (vector.size() != dim_) {
            throw std::invalid_argument("dimension mismatch");
        }
    }

    std::size_t dim_;
    Metric metric_;
    std::size_t m_;
    std::size_t ef_construction_;
    std::mt19937 rng_;
    double level_multiplier_ = 0.0;
    std::uint32_t entry_ = 0;
    int max_level_ = 0;
    AlignedVector data_;
    std::vector<std::vector<std::vector<std::uint32_t>>> links_;
};

}