#include <chrono>
#include <cstddef>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "vectorforge/batch.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/ivf_pq_index.hpp"
#include "vectorforge/recall.hpp"
#include "vectorforge/sq8_index.hpp"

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
static void report(const std::string& name, std::size_t bytes,
                   const std::vector<std::vector<Neighbor>>& truth, Search search) {
    std::vector<std::vector<Neighbor>> found;
    const auto start = Clock::now();
    for (std::size_t q = 0; q < kQueries; ++q) {
        found.push_back(search(q));
    }
    const std::chrono::duration<double> elapsed = Clock::now() - start;
    std::cout << name << ',' << recall_at_k(truth, found, 10) << ','
              << static_cast<double>(kQueries) / elapsed.count() << ','
              << static_cast<double>(bytes) / (1024.0 * 1024.0) << std::endl;
}

int main() {
    const auto data = clustered(kCount, 1);
    const auto queries = clustered(kQueries, 2);
    const std::span<const float> all(data);
    const auto row = [&](std::size_t i) { return all.subspan(i * kDim, kDim); };
    const auto query = [&](std::size_t q) {
        return std::span<const float>(queries).subspan(q * kDim, kDim);
    };

    FlatIndex flat(kDim, Metric::L2);
    Sq8Index sq8(kDim, Metric::L2);
    sq8.train(data);
    for (std::size_t i = 0; i < kCount; ++i) {
        flat.add(row(i));
        sq8.add(row(i));
    }
    const auto truth =
        batch_search(kQueries, 0, [&](std::size_t q) { return flat.search(query(q), 10); });
    const std::size_t raw_bytes = data.size() * sizeof(float);

    std::cout << "index,recall_at_10,qps,vector_mb\n";
    report("flat", raw_bytes, truth, [&](std::size_t q) { return flat.search(query(q), 10); });
    report("sq8", sq8.memory_bytes(), truth,
           [&](std::size_t q) { return sq8.search(query(q), 10); });

    for (const std::size_t m : {16u, 32u}) {
        IvfPqIndex pq(kDim, Metric::L2, 316, m);
        pq.train(data);
        for (std::size_t i = 0; i < kCount; ++i) {
            pq.add(row(i));
        }
        const std::string name = "ivfpq_m" + std::to_string(m);
        report(name, pq.memory_bytes(), truth,
               [&](std::size_t q) { return pq.search(query(q), 10, 16); });
        report(name + "_rerank100", pq.memory_bytes() + raw_bytes, truth, [&](std::size_t q) {
            return rerank(Metric::L2, query(q), pq.search(query(q), 100, 16), data, 10);
        });
    }
}