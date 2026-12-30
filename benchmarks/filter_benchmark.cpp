#include <chrono>
#include <cstddef>
#include <iostream>
#include <random>
#include <span>
#include <vector>

#include "vectorforge/batch.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/ivf_flat_index.hpp"
#include "vectorforge/recall.hpp"

using namespace vectorforge;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kDim = 128;
constexpr std::size_t kCount = 100000;
constexpr std::size_t kQueries = 500;

static std::vector<float> clustered(std::size_t count, unsigned seed) {
    std::mt19937 center_rng(7);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> centers(100 * kDim);
    for (float& x : centers) {
        x = uniform(center_rng);
    }

    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 0.5f);
    std::vector<float> data(count * kDim);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t d = 0; d < kDim; ++d) {
            data[i * kDim + d] = centers[(i % 100) * kDim + d] + noise(rng);
        }
    }
    return data;
}

template <class Search>
static void report(const char* name, int percent,
                   const std::vector<std::vector<Neighbor>>& truth, Search search) {
    std::vector<std::vector<Neighbor>> found;
    const auto start = Clock::now();
    for (std::size_t q = 0; q < kQueries; ++q) {
        found.push_back(search(q));
    }
    const std::chrono::duration<double> elapsed = Clock::now() - start;
    std::cout << name << ',' << percent << ',' << recall_at_k(truth, found, 10) << ','
              << static_cast<double>(kQueries) / elapsed.count() << std::endl;
}

int main() {
    const auto data = clustered(kCount, 1);
    const auto queries = clustered(kQueries, 2);
    const auto query = [&](std::size_t q) {
        return std::span<const float>(queries).subspan(q * kDim, kDim);
    };

    FlatIndex flat(kDim, Metric::L2);
    HnswIndex hnsw(kDim, Metric::L2);
    IvfFlatIndex ivf(kDim, Metric::L2, 316);
    ivf.train(data);
    for (std::size_t i = 0; i < kCount; ++i) {
        const auto row = std::span<const float>(data).subspan(i * kDim, kDim);
        flat.add(row);
        hnsw.add(row);
        ivf.add(row);
    }

    std::mt19937 rng(9);
    std::uniform_int_distribution<int> category(0, 99);
    std::vector<int> categories(kCount);
    for (int& value : categories) {
        value = category(rng);
    }

    std::cout << "index,selectivity_percent,recall_at_10,qps\n";
    for (const int percent : {50, 10, 1}) {
        Bitset filter(kCount);
        for (std::size_t i = 0; i < kCount; ++i) {
            if (categories[i] < percent) {
                filter.set(i);
            }
        }
        const auto truth = batch_search(kQueries, 0, [&](std::size_t q) {
            return flat.search_filtered(query(q), 10, filter);
        });
        report("flat", percent, truth,
               [&](std::size_t q) { return flat.search_filtered(query(q), 10, filter); });
        report("hnsw_graph", percent, truth, [&](std::size_t q) {
            return hnsw.search_filtered(query(q), 10, 100, filter, 0.0);
        });
        report("hnsw_auto", percent, truth,
               [&](std::size_t q) { return hnsw.search_filtered(query(q), 10, 100, filter); });
        report("ivf", percent, truth,
               [&](std::size_t q) { return ivf.search_filtered(query(q), 10, 16, filter); });
    }
}