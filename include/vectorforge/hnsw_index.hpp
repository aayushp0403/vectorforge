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

#include "vectorforge/aligned.hpp"
#include "vectorforge/bitset.hpp"
#include "vectorforge/distance.hpp"
#include "vectorforge/neighbor.hpp"
#include "vectorforge/quant_common.hpp"
#include "vectorforge/tombstones.hpp"
#include "vectorforge/trace.hpp"
#include "vectorforge/visited.hpp"

namespace vectorforge {

class HnswIndex {
public:
    static constexpr std::uint32_t kTypeId = 2;

    HnswIndex(std::size_t dim, Metric metric, std::size_t m = 16,
              std::size_t ef_construction = 200, std::uint32_t seed = 42)
        : dim_(dim), metric_(metric), m_(m), ef_construction_(ef_construction), rng_(seed) {
        if (dim == 0 || m < 2 || ef_construction == 0) {
            throw std::invalid_argument("invalid HNSW parameters");
        }
        level_multiplier_ = 1.0 / std::log(static_cast<double>(m));
    }

    std::size_t dim() const { return dim_; }

    std::size_t size() const { return links_.size(); }

    bool remove(std::uint32_t id) { return tombstones_.remove(id); }

    bool is_deleted(std::uint32_t id) const { return tombstones_.contains(id); }

    std::size_t deleted_count() const { return tombstones_.count(); }

    std::size_t active_size() const { return size() - deleted_count(); }

    std::uint32_t add(std::span<const float> vector) {
        check_dim(vector);
        const auto id = static_cast<std::uint32_t>(size());
        const int level = random_level();
        const auto prepared = prepare_vector(metric_, vector);
        data_.insert(data_.end(), prepared.begin(), prepared.end());
        links_.emplace_back(level + 1);
        tombstones_.append();

        if (id == 0) {
            entry_ = id;
            max_level_ = level;
            return id;
        }

        const auto query = row(id);
        Neighbor entry{entry_, prepared_distance(metric_, query, row(entry_))};
        for (int l = max_level_; l > level; --l) {
            entry = greedy_closest(query, entry, l);
        }

        std::vector<Neighbor> entries{entry};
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
        if (k == 0 || active_size() == 0) {
            return {};
        }

        const auto prepared = prepare_vector(metric_, query);
        if (tombstones_.count() == 0) {
            std::vector<Neighbor> entries{descend(prepared)};
            entries = search_layer(prepared, entries, std::max(ef_search, k), 0);
            if (entries.size() > k) {
                entries.resize(k);
                entries.shrink_to_fit();
            }
            return entries;
        }

        const auto accept = [&](std::uint32_t id) { return !tombstones_.test(id); };
        if (static_cast<double>(active_size()) <=
            kDeletedBruteForce * static_cast<double>(size())) {
            return scan(prepared, k, accept);
        }
        return beam(prepared, k, std::max(ef_search, k), accept);
    }

    std::vector<Neighbor> search_filtered(std::span<const float> query, std::size_t k,
                                          std::size_t ef_search, const Bitset& filter,
                                          double brute_force_below = 0.05) const {
        check_dim(query);
        if (filter.size() != size()) {
            throw std::invalid_argument("filter size mismatch");
        }
        if (k == 0 || active_size() == 0) {
            return {};
        }

        const auto prepared = prepare_vector(metric_, query);
        const bool pruned = tombstones_.count() > 0;
        const auto accept = [&](std::uint32_t id) {
            return filter.test(id) && !(pruned && tombstones_.test(id));
        };

        const double limit = brute_force_below * static_cast<double>(size());
        std::size_t allowed = pruned ? 0 : filter.count();
        if (pruned) {
            for (std::uint32_t id = 0;
                 id < size() && static_cast<double>(allowed) <= limit; ++id) {
                allowed += accept(id) ? 1 : 0;
            }
        }

        if (static_cast<double>(allowed) <= limit) {
            return scan(prepared, k, accept);
        }
        return beam(prepared, k, std::max(ef_search, k), accept);
    }

    bool valid() const {
        if (dim_ == 0 || !valid_metric(metric_) || m_ < 2 || ef_construction_ == 0 ||
            !std::isfinite(level_multiplier_) || level_multiplier_ <= 0.0) {
            return false;
        }
        const std::size_t count = links_.size();
        if (data_.size() % dim_ != 0 || data_.size() / dim_ != count ||
            !tombstones_.valid(count)) {
            return false;
        }
        if (count == 0) {
            return entry_ == 0 && max_level_ == 0;
        }
        if (entry_ >= count || max_level_ < 0 ||
            links_[entry_].size() != static_cast<std::size_t>(max_level_) + 1) {
            return false;
        }
        for (const auto& node : links_) {
            if (node.empty() || node.size() > static_cast<std::size_t>(max_level_) + 1) {
                return false;
            }
            for (std::size_t level = 0; level < node.size(); ++level) {
                for (const std::uint32_t id : node[level]) {
                    if (id >= count || links_[id].size() <= level) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    template <class Archive>
    void serialize(Archive& archive) {
        archive(dim_, metric_, m_, ef_construction_, level_multiplier_, entry_, max_level_, data_,
                tombstones_, links_);
    }
    int max_level() const { return max_level_; }

    std::uint32_t entry_point() const {
        if (size() == 0) {
            throw std::out_of_range("index is empty");
        }
        return entry_;
    }

    int node_level(std::uint32_t id) const {
        return static_cast<int>(links_.at(id).size()) - 1;
    }

    const std::vector<std::uint32_t>& neighbors(std::uint32_t id, int level) const {
        return links_.at(id).at(static_cast<std::size_t>(level));
    }

    HnswTrace search_trace(std::span<const float> query, std::size_t k,
                           std::size_t ef_search) const {
        check_dim(query);
        HnswTrace trace;
        if (k == 0 || active_size() == 0) {
            return trace;
        }
        const auto prepared = prepare_vector(metric_, query);
        const auto measure = [&](std::uint32_t id) {
            ++trace.distance_evals;
            return Neighbor{id, prepared_distance(metric_, prepared, row(id))};
        };
        TopK top(k);

        if (tombstones_.count() > 0 &&
            static_cast<double>(active_size()) <=
                kDeletedBruteForce * static_cast<double>(size())) {
            trace.used_fallback = true;
            for (std::uint32_t id = 0; id < size(); ++id) {
                if (tombstones_.test(id)) {
                    continue;
                }
                const Neighbor next = measure(id);
                trace.steps.push_back({0, -1, id, next.distance, StepKind::FallbackScan});
                top.push(id, next.distance);
            }
            trace.results = top.take();
            return trace;
        }

        const Closer closer;
        Neighbor entry = measure(entry_);
        trace.steps.push_back(
            {max_level_, -1, entry_, entry.distance, StepKind::EntryPoint});
        for (int l = max_level_; l > 0; --l) {
            bool moved = true;
            while (moved) {
                moved = false;
                const std::uint32_t origin = entry.id;
                for (const std::uint32_t id : links_[origin][l]) {
                    const Neighbor next = measure(id);
                    if (closer(next, entry)) {
                        entry = next;
                        moved = true;
                        trace.steps.push_back({l, static_cast<std::int64_t>(origin), id,
                                               next.distance, StepKind::GreedyHop});
                    }
                }
            }
        }

        const std::size_t ef = std::max(ef_search, k);
        VisitedSet& visited = thread_visited(size());
        std::priority_queue<Neighbor, std::vector<Neighbor>, Farther> candidates;
        std::priority_queue<Neighbor, std::vector<Neighbor>, Closer> best;

        const auto consider = [&](const Neighbor& next) {
            if (best.size() < ef || closer(next, best.top())) {
                candidates.push(next);
                if (!tombstones_.test(next.id)) {
                    best.push(next);
                    if (best.size() > ef) {
                        best.pop();
                    }
                }
            }
        };

        visited.insert(entry.id);
        trace.steps.push_back({0, -1, entry.id, entry.distance, StepKind::Layer0Visit});
        consider(entry);
        while (!candidates.empty()) {
            const Neighbor current = candidates.top();
            candidates.pop();
            if (best.size() >= ef && closer(best.top(), current)) {
                break;
            }
            for (const std::uint32_t id : links_[current.id][0]) {
                if (!visited.insert(id)) {
                    continue;
                }
                const Neighbor next = measure(id);
                trace.steps.push_back({0, static_cast<std::int64_t>(current.id), id,
                                       next.distance, StepKind::Layer0Visit});
                consider(next);
            }
        }

        while (!best.empty()) {
            top.push(best.top().id, best.top().distance);
            best.pop();
        }
        trace.results = top.take();
        return trace;
    }
private:
    static constexpr double kDeletedBruteForce = 0.05;

    struct Farther {
        bool operator()(const Neighbor& a, const Neighbor& b) const { return Closer{}(b, a); }
    };

    std::span<const float> row(std::uint32_t id) const {
        return {data_.data() + static_cast<std::size_t>(id) * dim_, dim_};
    }

    std::size_t max_links(int level) const { return level == 0 ? 2 * m_ : m_; }

    int random_level() {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double sample = std::max(1.0 - uniform(rng_), 1e-12);
        return static_cast<int>(-std::log(sample) * level_multiplier_);
    }

    Neighbor greedy_closest(std::span<const float> query, Neighbor current, int level) const {
        const Closer closer;
        bool moved = true;
        while (moved) {
            moved = false;
            for (const std::uint32_t id : links_[current.id][level]) {
                const Neighbor next{id, prepared_distance(metric_, query, row(id))};
                if (closer(next, current)) {
                    current = next;
                    moved = true;
                }
            }
        }
        return current;
    }

    Neighbor descend(std::span<const float> query) const {
        Neighbor entry{entry_, prepared_distance(metric_, query, row(entry_))};
        for (int l = max_level_; l > 0; --l) {
            entry = greedy_closest(query, entry, l);
        }
        return entry;
    }

    template <class Accept>
    std::vector<Neighbor> scan(std::span<const float> query, std::size_t k, Accept accept) const {
        TopK top(k);
        for (std::uint32_t id = 0; id < size(); ++id) {
            if (accept(id)) {
                top.push(id, prepared_distance(metric_, query, row(id)));
            }
        }
        return top.take();
    }

    template <class Accept>
    std::vector<Neighbor> beam(std::span<const float> query, std::size_t k, std::size_t ef,
                               Accept accept) const {
        const Neighbor entry = descend(query);
        const Closer closer;
        VisitedSet& visited = thread_visited(size());
        std::priority_queue<Neighbor, std::vector<Neighbor>, Farther> candidates;
        std::priority_queue<Neighbor, std::vector<Neighbor>, Closer> best;

        const auto consider = [&](const Neighbor& next) {
            if (best.size() < ef || closer(next, best.top())) {
                candidates.push(next);
                if (accept(next.id)) {
                    best.push(next);
                    if (best.size() > ef) {
                        best.pop();
                    }
                }
            }
        };

        visited.insert(entry.id);
        consider(entry);
        while (!candidates.empty()) {
            const Neighbor current = candidates.top();
            candidates.pop();
            if (best.size() >= ef && closer(best.top(), current)) {
                break;
            }
            for (const std::uint32_t id : links_[current.id][0]) {
                if (visited.insert(id)) {
                    consider({id, prepared_distance(metric_, query, row(id))});
                }
            }
        }

        TopK top(k);
        while (!best.empty()) {
            top.push(best.top().id, best.top().distance);
            best.pop();
        }
        return top.take();
    }

    std::vector<Neighbor> search_layer(std::span<const float> query,
                                       const std::vector<Neighbor>& entries, std::size_t ef,
                                       int level) const {
        const Closer closer;
        VisitedSet& visited = thread_visited(size());
        std::priority_queue<Neighbor, std::vector<Neighbor>, Farther> candidates;
        std::priority_queue<Neighbor, std::vector<Neighbor>, Closer> best;

        for (const Neighbor& entry : entries) {
            visited.insert(entry.id);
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
                if (!visited.insert(id)) {
                    continue;
                }
                const Neighbor next{id, prepared_distance(metric_, query, row(id))};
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
                    return prepared_distance(metric_, row(candidate.id), row(id)) >
                           candidate.distance;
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
            candidates.push_back({other, prepared_distance(metric_, row(id), row(other))});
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
    Tombstones tombstones_;
    std::vector<std::vector<std::vector<std::uint32_t>>> links_;
};

}