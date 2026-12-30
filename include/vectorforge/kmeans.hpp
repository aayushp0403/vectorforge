#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "vectorforge/distance.hpp"
#include "vectorforge/quant_common.hpp"

namespace vectorforge {

inline std::size_t nearest_row(std::span<const float> rows, std::span<const float> point,
                               Metric metric = Metric::L2) {
    const std::size_t dim = point.size();
    std::size_t best = 0;
    float best_distance = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < rows.size() / dim; ++i) {
        const float d = prepared_distance(metric, point, rows.subspan(i * dim, dim));
        if (d < best_distance) {
            best = i;
            best_distance = d;
        }
    }
    return best;
}

inline std::vector<float> kmeans(std::span<const float> data, std::size_t dim, std::size_t k,
                                 std::mt19937& rng, Metric metric = Metric::L2,
                                 std::size_t iterations = 15) {
    const std::size_t count = data.size() / dim;
    if (k == 0 || count < k) {
        throw std::invalid_argument("not enough training data");
    }
    const auto point = [&](std::size_t i) { return data.subspan(i * dim, dim); };

    std::uniform_int_distribution<std::size_t> pick(0, count - 1);
    std::vector<float> centroids;
    centroids.reserve(k * dim);
    const auto append = [&](std::size_t i) {
        centroids.insert(centroids.end(), point(i).begin(), point(i).end());
    };

    append(pick(rng));
    std::vector<float> nearest(count, std::numeric_limits<float>::max());
    for (std::size_t c = 1; c < k; ++c) {
        const std::span<const float> last(centroids.data() + (c - 1) * dim, dim);
        double total = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            nearest[i] = std::min(nearest[i], l2_squared(point(i), last));
            total += nearest[i];
        }
        if (total == 0.0) {
            append(pick(rng));
            continue;
        }
        std::discrete_distribution<std::size_t> weighted(nearest.begin(), nearest.end());
        append(weighted(rng));
    }

    std::vector<std::size_t> assignment(count, k);
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        bool changed = false;
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t best = nearest_row(centroids, point(i), metric);
            changed = changed || best != assignment[i];
            assignment[i] = best;
        }
        if (!changed) {
            break;
        }

        std::vector<float> sums(k * dim, 0.0f);
        std::vector<std::size_t> sizes(k, 0);
        for (std::size_t i = 0; i < count; ++i) {
            ++sizes[assignment[i]];
            for (std::size_t d = 0; d < dim; ++d) {
                sums[assignment[i] * dim + d] += data[i * dim + d];
            }
        }
        for (std::size_t c = 0; c < k; ++c) {
            if (sizes[c] == 0) {
                const auto replacement = point(pick(rng));
                std::copy(replacement.begin(), replacement.end(), centroids.begin() + c * dim);
                continue;
            }
            const std::span<float> mean(sums.data() + c * dim, dim);
            for (float& x : mean) {
                x /= static_cast<float>(sizes[c]);
            }
            const auto prepared = prepare_vector(metric, mean);
            std::copy(prepared.begin(), prepared.end(), centroids.begin() + c * dim);
        }
    }
    return centroids;
}

}