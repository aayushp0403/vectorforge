#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "vectorforge/flat_index.hpp"
#include "vectorforge/recall.hpp"

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::cerr << "FAILED line " << __LINE__ << ": " #cond << "\n"; \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

using namespace vectorforge;
using Vec = std::vector<float>;

static bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

static void test_distances() {
    const Vec a{1, 2, 3};
    const Vec b{4, 6, 3};
    CHECK(near(distance(Metric::L2, a, b), 25.0f));
    CHECK(near(distance(Metric::InnerProduct, a, b), -25.0f));
    CHECK(near(distance(Metric::Cosine, Vec{1, 0}, Vec{0, 1}), 1.0f));
    CHECK(near(distance(Metric::Cosine, Vec{1, 1}, Vec{2, 2}), 0.0f));
    CHECK(near(distance(Metric::Cosine, Vec{0, 0}, Vec{1, 1}), 1.0f));
}

static void test_search_order() {
    FlatIndex l2(2, Metric::L2);
    FlatIndex ip(2, Metric::InnerProduct);
    for (const Vec& v : {Vec{0, 0}, Vec{1, 0}, Vec{3, 0}, Vec{0, 2}}) {
        l2.add(v);
        ip.add(v);
    }

    const auto near_l2 = l2.search(Vec{0.9f, 0}, 3);
    CHECK(near_l2.size() == 3);
    CHECK(near_l2[0].id == 1 && near_l2[1].id == 0 && near_l2[2].id == 2);

    const auto near_ip = ip.search(Vec{1, 0}, 3);
    CHECK(near_ip[0].id == 2 && near_ip[1].id == 1 && near_ip[2].id == 0);

    CHECK(l2.search(Vec{0, 0}, 10).size() == 4);
    CHECK(l2.search(Vec{0, 0}, 0).empty());

    FlatIndex cosine(2, Metric::Cosine);
    cosine.add(Vec{10, 0});
    cosine.add(Vec{1, 1});
    cosine.add(Vec{0, 5});
    CHECK(cosine.search(Vec{2, 2}, 1)[0].id == 1);
}

static void test_dimension_mismatch() {
    FlatIndex index(3, Metric::L2);
    bool thrown = false;
    try {
        index.add(Vec{1, 2});
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    CHECK(thrown);
}

static void test_against_full_sort() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    const auto random_vec = [&] {
        Vec v(16);
        for (float& x : v) {
            x = uniform(rng);
        }
        return v;
    };

    FlatIndex index(16, Metric::L2);
    std::vector<Vec> data;
    for (int i = 0; i < 500; ++i) {
        data.push_back(random_vec());
        index.add(data.back());
    }

    for (int q = 0; q < 20; ++q) {
        const Vec query = random_vec();
        std::vector<Neighbor> all;
        for (std::uint32_t i = 0; i < data.size(); ++i) {
            all.push_back({i, l2_squared(query, data[i])});
        }
        std::sort(all.begin(), all.end(), Closer{});
        const auto top = index.search(query, 10);
        CHECK(top.size() == 10);
        for (std::size_t i = 0; i < top.size(); ++i) {
            CHECK(top[i].id == all[i].id);
        }
    }
}

static void test_recall() {
    const std::vector<std::vector<Neighbor>> truth{{{1, 0.1f}, {2, 0.2f}}};
    const std::vector<std::vector<Neighbor>> found{{{2, 0.2f}, {9, 0.9f}}};
    CHECK(recall_at_k(truth, truth, 2) == 1.0);
    CHECK(recall_at_k(truth, found, 2) == 0.5);
    CHECK(recall_at_k(truth, found, 1) == 0.0);
}

int main() {
    test_distances();
    test_search_order();
    test_dimension_mismatch();
    test_against_full_sort();
    test_recall();
    std::cout << "All tests passed\n";
}