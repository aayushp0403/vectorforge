#include <cstddef>
#include <iostream>
#include <random>
#include <span>
#include <vector>

#include "check.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/ivf_flat_index.hpp"
#include "vectorforge/recall.hpp"

using namespace vectorforge;

constexpr std::size_t kDim = 16;
constexpr std::size_t kCount = 3000;

static std::vector<float> random_data(std::size_t count, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> data(count * kDim);
    for (float& x : data) {
        x = uniform(rng);
    }
    return data;
}

static bool allowed(const std::vector<Neighbor>& result, const Bitset& filter) {
    for (const Neighbor& neighbor : result) {
        if (!filter.test(neighbor.id)) {
            return false;
        }
    }
    return true;
}

int main() {
    const auto data = random_data(kCount, 1);
    const auto queries = random_data(50, 2);

    FlatIndex flat(kDim, Metric::L2);
    HnswIndex hnsw(kDim, Metric::L2);
    IvfFlatIndex ivf(kDim, Metric::L2, 16);
    ivf.train(data);
    for (std::size_t i = 0; i < kCount; ++i) {
        const std::span<const float> row(data.data() + i * kDim, kDim);
        flat.add(row);
        hnsw.add(row);
        ivf.add(row);
    }

    for (const std::size_t step : {2u, 10u}) {
        Bitset filter(kCount);
        for (std::size_t i = 0; i < kCount; i += step) {
            filter.set(i);
        }
        CHECK(filter.count() == kCount / step);

        std::vector<std::vector<Neighbor>> truth, graph;
        for (std::size_t q = 0; q < 50; ++q) {
            const std::span<const float> query(queries.data() + q * kDim, kDim);
            truth.push_back(flat.search_filtered(query, 10, filter));
            graph.push_back(hnsw.search_filtered(query, 10, 200, filter, 0.0));
            const auto brute = hnsw.search_filtered(query, 10, 200, filter, 1.0);
            const auto probed = ivf.search_filtered(query, 10, 16, filter);

            CHECK(truth.back().size() == 10);
            CHECK(allowed(truth.back(), filter));
            CHECK(allowed(graph.back(), filter));
            for (std::size_t i = 0; i < 10; ++i) {
                CHECK(brute[i].id == truth.back()[i].id);
                CHECK(probed[i].id == truth.back()[i].id);
            }
        }
        const double recall = recall_at_k(truth, graph, 10);
        std::cout << "filter 1/" << step << " hnsw_graph recall@10=" << recall << "\n";
        CHECK(recall >= 0.90);
    }

    const Bitset empty(kCount);
    const std::span<const float> query(queries.data(), kDim);
    CHECK(flat.search_filtered(query, 10, empty).empty());
    CHECK(hnsw.search_filtered(query, 10, 50, empty).empty());
    CHECK(ivf.search_filtered(query, 10, 4, empty).empty());
    std::cout << "All tests passed\n";
}