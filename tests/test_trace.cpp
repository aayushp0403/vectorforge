#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/ivf_flat_index.hpp"

using namespace vectorforge;

constexpr std::size_t kDim = 8;
constexpr std::size_t kCount = 2000;

static std::vector<float> random_data(std::size_t count, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> data(count * kDim);
    for (float& x : data) {
        x = uniform(rng);
    }
    return data;
}

static std::span<const float> row(const std::vector<float>& data, std::size_t i) {
    return {data.data() + i * kDim, kDim};
}

static bool same(const std::vector<Neighbor>& a, const std::vector<Neighbor>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const Neighbor& x, const Neighbor& y) {
                          return x.id == y.id && x.distance == y.distance;
                      });
}

static void check_parity(const HnswIndex& hnsw, const IvfFlatIndex& ivf,
                         const std::vector<float>& queries, bool fallback) {
    for (std::size_t q = 0; q < 30; ++q) {
        const auto query = row(queries, q);

        const HnswTrace walk = hnsw.search_trace(query, 10, 50);
        CHECK(same(walk.results, hnsw.search(query, 10, 50)));
        CHECK(!walk.steps.empty() && walk.distance_evals > 0);
        CHECK(walk.used_fallback == fallback);
        for (const TraceStep& step : walk.steps) {
            CHECK(step.to < hnsw.size());
            CHECK(step.layer >= 0 && step.layer <= hnsw.max_level());
            if (step.from >= 0) {
                const auto& links =
                    hnsw.neighbors(static_cast<std::uint32_t>(step.from), step.layer);
                CHECK(std::find(links.begin(), links.end(), step.to) != links.end());
            }
        }

        const IvfTrace probe = ivf.search_trace(query, 10, 4);
        CHECK(same(probe.results, ivf.search(query, 10, 4)));
        CHECK(probe.probed_cells.size() == 4);
        CHECK(probe.distance_evals == ivf.nlist() + probe.scanned_ids.size());
        for (const std::uint32_t id : probe.scanned_ids) {
            CHECK(!ivf.is_deleted(id));
        }
    }
}

int main() {
    const auto data = random_data(kCount, 1);
    const auto queries = random_data(30, 2);
    HnswIndex hnsw(kDim, Metric::L2);
    IvfFlatIndex ivf(kDim, Metric::L2, 16);

    CHECK(hnsw.search_trace(row(queries, 0), 10, 50).steps.empty());
    ivf.train(data);
    CHECK(ivf.search_trace(row(queries, 0), 10, 4).results.empty());

    for (std::size_t i = 0; i < kCount; ++i) {
        hnsw.add(row(data, i));
        ivf.add(row(data, i));
    }
    check_parity(hnsw, ivf, queries, false);

    for (std::uint32_t id = 0; id < kCount; id += 2) {
        hnsw.remove(id);
        ivf.remove(id);
    }
    check_parity(hnsw, ivf, queries, false);

    for (std::uint32_t id = 0; id < kCount; ++id) {
        if (id % 33 != 0) {
            hnsw.remove(id);
            ivf.remove(id);
        }
    }
    check_parity(hnsw, ivf, queries, true);

    for (std::uint32_t id = 0; id < kCount; ++id) {
        hnsw.remove(id);
        ivf.remove(id);
    }
    CHECK(hnsw.search_trace(row(queries, 0), 10, 50).results.empty());
    CHECK(ivf.search_trace(row(queries, 0), 10, 4).results.empty());

    bool thrown = false;
    try {
        static_cast<void>(hnsw.neighbors(static_cast<std::uint32_t>(kCount), 0));
    } catch (const std::out_of_range&) {
        thrown = true;
    }
    CHECK(thrown);
    std::cout << "All tests passed\n";
}