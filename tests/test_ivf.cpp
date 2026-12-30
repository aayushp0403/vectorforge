#include <cstddef>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/ivf_flat_index.hpp"
#include "vectorforge/recall.hpp"

using namespace vectorforge;
using Vec = std::vector<float>;

static std::vector<Vec> clustered_vectors(std::size_t count, std::size_t dim, unsigned seed) {
    std::mt19937 center_rng(7);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<Vec> centers(50, Vec(dim));
    for (Vec& center : centers) {
        for (float& x : center) {
            x = uniform(center_rng);
        }
    }

    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 0.2f);
    std::vector<Vec> vectors(count);
    for (std::size_t i = 0; i < count; ++i) {
        vectors[i] = centers[i % centers.size()];
        for (float& x : vectors[i]) {
            x += noise(rng);
        }
    }
    return vectors;
}

static void test_untrained() {
    IvfFlatIndex index(2, Metric::L2, 4);
    bool thrown = false;
    try {
        index.add(Vec{0, 0});
    } catch (const std::logic_error&) {
        thrown = true;
    }
    CHECK(thrown);
}

static void test_recall(Metric metric, const char* name, double minimum) {
    const std::size_t dim = 32;
    const std::size_t nlist = 64;
    const auto data = clustered_vectors(5000, dim, 1);
    const auto queries = clustered_vectors(100, dim, 2);

    Vec training;
    for (const Vec& v : data) {
        training.insert(training.end(), v.begin(), v.end());
    }

    FlatIndex flat(dim, metric);
    IvfFlatIndex ivf(dim, metric, nlist);
    ivf.train(training);
    for (const Vec& v : data) {
        flat.add(v);
        ivf.add(v);
    }
    CHECK(ivf.size() == data.size());

    std::vector<std::vector<Neighbor>> truth;
    for (const Vec& q : queries) {
        truth.push_back(flat.search(q, 100));
    }

    double previous = 0.0;
    for (const std::size_t nprobe : {1u, 4u, 16u, 64u}) {
        std::vector<std::vector<Neighbor>> found;
        for (const Vec& q : queries) {
            found.push_back(ivf.search(q, 100, nprobe));
        }
        const double r1 = recall_at_k(truth, found, 1);
        const double r10 = recall_at_k(truth, found, 10);
        const double r100 = recall_at_k(truth, found, 100);
        std::cout << name << " nprobe=" << nprobe << " R@1=" << r1 << " R@10=" << r10
                  << " R@100=" << r100 << std::endl;
        CHECK(r10 >= previous);
        previous = r10;
        if (nprobe == 16) {
            CHECK(r10 >= minimum);
            CHECK(r100 >= minimum);
        }
        if (nprobe == nlist) {
            CHECK(r1 == 1.0);
            CHECK(r10 == 1.0);
            CHECK(r100 == 1.0);
        }
    }
}

int main() {
    test_untrained();
    test_recall(Metric::L2, "L2", 0.90);
    test_recall(Metric::Cosine, "Cosine", 0.90);
    test_recall(Metric::InnerProduct, "IP", 0.80);
    std::cout << "All tests passed\n";
}