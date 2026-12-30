#include <cstddef>
#include <iostream>
#include <random>
#include <span>
#include <vector>

#include "check.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/ivf_pq_index.hpp"
#include "vectorforge/recall.hpp"
#include "vectorforge/sq8_index.hpp"

using namespace vectorforge;

static std::vector<float> clustered(std::size_t count, std::size_t dim, unsigned seed) {
    std::mt19937 center_rng(7);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> centers(50 * dim);
    for (float& x : centers) {
        x = uniform(center_rng);
    }

    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 0.2f);
    std::vector<float> data(count * dim);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t d = 0; d < dim; ++d) {
            data[i * dim + d] = centers[(i % 50) * dim + d] + noise(rng);
        }
    }
    return data;
}

static void test_metric(Metric metric, const char* name) {
    const std::size_t dim = 32;
    const auto data = clustered(5000, dim, 1);
    const auto queries = clustered(100, dim, 2);
    const std::span<const float> all(data);

    FlatIndex flat(dim, metric);
    Sq8Index sq8(dim, metric);
    IvfPqIndex pq(dim, metric, 32, 8);
    sq8.train(data);
    pq.train(data);
    for (std::size_t i = 0; i < 5000; ++i) {
        const auto row = all.subspan(i * dim, dim);
        flat.add(row);
        sq8.add(row);
        pq.add(row);
    }

    std::vector<std::vector<Neighbor>> truth, scalar, coded, refined;
    for (std::size_t q = 0; q < 100; ++q) {
        const auto query = std::span<const float>(queries).subspan(q * dim, dim);
        truth.push_back(flat.search(query, 10));
        scalar.push_back(sq8.search(query, 10));
        coded.push_back(pq.search(query, 10, 8));
        refined.push_back(rerank(metric, query, pq.search(query, 100, 8), data, 10));
    }

    const double r_sq8 = recall_at_k(truth, scalar, 10);
    const double r_pq = recall_at_k(truth, coded, 10);
    const double r_refined = recall_at_k(truth, refined, 10);
    std::cout << name << " sq8=" << r_sq8 << " ivfpq=" << r_pq << " ivfpq_rerank=" << r_refined
              << "\n";
    CHECK(r_sq8 >= 0.90);
    CHECK(r_pq >= 0.25);
    CHECK(r_refined >= 0.90);
}

int main() {
    test_metric(Metric::L2, "L2");
    test_metric(Metric::Cosine, "Cosine");
    test_metric(Metric::InnerProduct, "IP");
    std::cout << "All tests passed\n";
}