#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

#include "check.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/recall.hpp"

using namespace vectorforge;
using Vec = std::vector<float>;

static std::vector<Vec> random_vectors(std::size_t count, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<Vec> vectors(count, Vec(dim));
    for (Vec& v : vectors) {
        for (float& x : v) {
            x = uniform(rng);
        }
    }
    return vectors;
}

static void test_edge_cases() {
    HnswIndex index(2, Metric::L2);
    CHECK(index.search(Vec{0, 0}, 5, 10).empty());

    index.add(Vec{0, 0});
    index.add(Vec{1, 0});
    index.add(Vec{3, 0});
    CHECK(index.search(Vec{0, 0}, 0, 10).empty());

    const auto result = index.search(Vec{0.9f, 0}, 10, 10);
    CHECK(result.size() == 3);
    CHECK(result[0].id == 1 && result[1].id == 0 && result[2].id == 2);

    HnswIndex cosine(2, Metric::Cosine);
    cosine.add(Vec{0, 0});
    CHECK(cosine.search(Vec{1, 1}, 1, 10)[0].distance == 1.0f);
}

static void test_recall(Metric metric, const char* name, double top, double deep) {
    const std::size_t dim = 32;
    const auto data = random_vectors(5000, dim, 1);
    const auto queries = random_vectors(100, dim, 2);

    FlatIndex flat(dim, metric);
    HnswIndex hnsw(dim, metric);
    for (const Vec& v : data) {
        flat.add(v);
        hnsw.add(v);
    }

    std::vector<std::vector<Neighbor>> truth;
    for (const Vec& q : queries) {
        truth.push_back(flat.search(q, 100));
    }

    for (const std::size_t ef : {100u, 200u, 400u}) {
        std::vector<std::vector<Neighbor>> found;
        for (const Vec& q : queries) {
            found.push_back(hnsw.search(q, 100, ef));
        }
        const double r1 = recall_at_k(truth, found, 1);
        const double r10 = recall_at_k(truth, found, 10);
        const double r100 = recall_at_k(truth, found, 100);
        std::cout << name << " ef=" << ef << " R@1=" << r1 << " R@10=" << r10
                  << " R@100=" << r100 << std::endl;
        if (ef >= 200) {
            CHECK(r1 >= top);
            CHECK(r10 >= top);
            CHECK(r100 >= deep);
        }
    }
}

int main() {
    test_edge_cases();
    test_recall(Metric::L2, "L2", 0.95, 0.90);
    test_recall(Metric::Cosine, "Cosine", 0.95, 0.90);
    test_recall(Metric::InnerProduct, "IP", 0.80, 0.80);
    std::cout << "All tests passed\n";
}