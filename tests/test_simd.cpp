#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

#include "check.hpp"
#include "vectorforge/batch.hpp"
#include "vectorforge/distance.hpp"
#include "vectorforge/flat_index.hpp"

using namespace vectorforge;

static bool close(float a, float b) {
    return std::fabs(a - b) <= 1e-4f * (1.0f + std::fabs(a));
}

int main() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    const auto random_vec = [&](std::size_t dim) {
        std::vector<float> v(dim);
        for (float& x : v) {
            x = uniform(rng);
        }
        return v;
    };

    if (has_avx2()) {
        for (const std::size_t dim : {1u, 7u, 8u, 15u, 16u, 17u, 100u, 128u, 768u}) {
            const auto a = random_vec(dim);
            const auto b = random_vec(dim);
            CHECK(close(dot_scalar(a, b), dot_avx2(a, b)));
            CHECK(close(l2_squared_scalar(a, b), l2_squared_avx2(a, b)));
        }
    }

    FlatIndex index(32, Metric::L2);
    for (int i = 0; i < 2000; ++i) {
        index.add(random_vec(32));
    }
    std::vector<std::vector<float>> queries;
    for (int i = 0; i < 100; ++i) {
        queries.push_back(random_vec(32));
    }

    const auto results = batch_search(queries.size(), 4, [&](std::size_t q) {
        return index.search(queries[q], 10);
    });
    for (std::size_t q = 0; q < queries.size(); ++q) {
        const auto expected = index.search(queries[q], 10);
        CHECK(results[q].size() == expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK(results[q][i].id == expected[i].id);
        }
    }
    std::cout << "All tests passed\n";
}