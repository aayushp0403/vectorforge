#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/ivf_flat_index.hpp"
#include "vectorforge/ivf_pq_index.hpp"
#include "vectorforge/recall.hpp"
#include "vectorforge/serialization.hpp"
#include "vectorforge/sq8_index.hpp"

using namespace vectorforge;

constexpr std::size_t kDim = 16;
constexpr const char* kFile = "test_delete.idx";

static std::vector<float> random_data(std::size_t count, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> data(count * dim);
    for (float& x : data) {
        x = uniform(rng);
    }
    return data;
}

static std::span<const float> row(const std::vector<float>& data, std::size_t dim,
                                  std::size_t i) {
    return {data.data() + i * dim, dim};
}

static bool same(const std::vector<Neighbor>& a, const std::vector<Neighbor>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id || a[i].distance != b[i].distance) {
            return false;
        }
    }
    return true;
}

template <class Action>
static bool throws_out_of_range(Action action) {
    try {
        action();
    } catch (const std::out_of_range&) {
        return true;
    }
    return false;
}

template <class Index, class Search>
static double verify(const Index& index, const FlatIndex& flat, const std::vector<float>& queries,
                     Search search) {
    std::vector<std::vector<Neighbor>> truth, found;
    for (std::size_t q = 0; q < queries.size() / kDim; ++q) {
        const auto query = row(queries, kDim, q);
        truth.push_back(flat.search(query, 10));
        found.push_back(search(index, query));
        CHECK(found.back().size() == 10);
        for (const Neighbor& neighbor : found.back()) {
            CHECK(!index.is_deleted(neighbor.id));
        }
    }
    return recall_at_k(truth, found, 10);
}

template <class Index, class Search>
static void test_lifecycle(const char* name, Index index, Index restored, Search search,
                           double minimum) {
    const auto data = random_data(2500, kDim, 1);
    const auto queries = random_data(20, kDim, 2);
    FlatIndex flat(kDim, Metric::L2);

    CHECK(throws_out_of_range([&] { index.remove(0); }));
    for (std::size_t i = 0; i < 2000; ++i) {
        CHECK(index.add(row(data, kDim, i)) == i);
        flat.add(row(data, kDim, i));
    }
    CHECK(index.active_size() == 2000 && index.deleted_count() == 0);

    std::vector<std::uint32_t> victims;
    for (std::size_t q = 0; q < 20; ++q) {
        for (const Neighbor& neighbor : search(index, row(queries, kDim, q))) {
            victims.push_back(neighbor.id);
        }
    }
    for (const std::uint32_t id : victims) {
        const bool first = !flat.is_deleted(id);
        CHECK(index.remove(id) == first);
        CHECK(!index.remove(id));
        CHECK(index.is_deleted(id));
        flat.remove(id);
    }
    CHECK(index.size() == 2000);
    CHECK(index.deleted_count() == flat.deleted_count());
    CHECK(index.active_size() == flat.active_size());
    CHECK(verify(index, flat, queries, search) >= minimum);

    for (std::size_t i = 2000; i < 2500; ++i) {
        CHECK(index.add(row(data, kDim, i)) == i);
        CHECK(!index.is_deleted(static_cast<std::uint32_t>(i)));
        flat.add(row(data, kDim, i));
    }
    const double recall = verify(index, flat, queries, search);
    std::cout << name << " recall@10 after delete and add=" << recall << std::endl;
    CHECK(recall >= minimum);

    save_index(index, kFile);
    load_index(restored, kFile);
    CHECK(restored.size() == index.size());
    CHECK(restored.deleted_count() == index.deleted_count());
    for (std::uint32_t id = 0; id < index.size(); ++id) {
        CHECK(restored.is_deleted(id) == index.is_deleted(id));
    }
    for (std::size_t q = 0; q < 20; ++q) {
        const auto query = row(queries, kDim, q);
        CHECK(same(search(index, query), search(restored, query)));
    }

    const auto end = static_cast<std::uint32_t>(index.size());
    CHECK(throws_out_of_range([&] { index.remove(end); }));
    CHECK(throws_out_of_range([&] { static_cast<void>(index.is_deleted(end)); }));

    for (std::uint32_t id = 0; id < end; ++id) {
        index.remove(id);
    }
    CHECK(index.active_size() == 0 && index.deleted_count() == end);
    CHECK(search(index, row(queries, kDim, 0)).empty());
    CHECK(index.add(row(data, kDim, 0)) == end);
    CHECK(search(index, row(queries, kDim, 0)).size() == 1);
}

static void test_hnsw_churn() {
    const std::size_t dim = 32;
    const std::size_t count = 5000;
    const auto data = random_data(count, dim, 3);
    const auto queries = random_data(100, dim, 4);
    FlatIndex flat(dim, Metric::L2);
    HnswIndex hnsw(dim, Metric::L2);
    for (std::size_t i = 0; i < count; ++i) {
        flat.add(row(data, dim, i));
        hnsw.add(row(data, dim, i));
    }

    for (const std::uint32_t keep : {2u, 10u, 33u}) {
        for (std::uint32_t id = 0; id < count; ++id) {
            if (id % keep != 0) {
                flat.remove(id);
                hnsw.remove(id);
            }
        }
        std::vector<std::vector<Neighbor>> truth, found;
        for (std::size_t q = 0; q < 100; ++q) {
            const auto query = row(queries, dim, q);
            truth.push_back(flat.search(query, 10));
            found.push_back(hnsw.search(query, 10, 100));
            for (const Neighbor& neighbor : found.back()) {
                CHECK(!hnsw.is_deleted(neighbor.id));
            }
        }
        const double recall = recall_at_k(truth, found, 10);
        std::cout << "hnsw active=" << hnsw.active_size() << " recall@10=" << recall << std::endl;
        CHECK(recall >= (keep == 33 ? 1.0 : 0.95));

        flat = FlatIndex(dim, Metric::L2);
        for (std::size_t i = 0; i < count; ++i) {
            flat.add(row(data, dim, i));
        }
        HnswIndex fresh(dim, Metric::L2);
        for (std::size_t i = 0; i < count; ++i) {
            fresh.add(row(data, dim, i));
        }
        hnsw = fresh;
    }
}

static void test_filtered() {
    const std::size_t count = 3000;
    const auto data = random_data(count, kDim, 5);
    const auto queries = random_data(30, kDim, 6);
    FlatIndex flat(kDim, Metric::L2);
    HnswIndex hnsw(kDim, Metric::L2);
    IvfFlatIndex ivf(kDim, Metric::L2, 16);
    ivf.train(data);
    for (std::size_t i = 0; i < count; ++i) {
        flat.add(row(data, kDim, i));
        hnsw.add(row(data, kDim, i));
        ivf.add(row(data, kDim, i));
    }
    for (std::uint32_t id = 0; id < count; id += 2) {
        flat.remove(id);
        hnsw.remove(id);
        ivf.remove(id);
    }

    Bitset filter(count);
    for (std::size_t i = 0; i < count; i += 3) {
        filter.set(i);
    }

    std::vector<std::vector<Neighbor>> truth, graph;
    for (std::size_t q = 0; q < 30; ++q) {
        const auto query = row(queries, kDim, q);
        const auto expected = flat.search_filtered(query, 10, filter);
        CHECK(expected.size() == 10);
        for (const Neighbor& neighbor : expected) {
            CHECK(filter.test(neighbor.id) && !flat.is_deleted(neighbor.id));
        }
        const auto walked = hnsw.search_filtered(query, 10, 100, filter, 0.0);
        for (const Neighbor& neighbor : walked) {
            CHECK(filter.test(neighbor.id) && !hnsw.is_deleted(neighbor.id));
        }
        CHECK(same(hnsw.search_filtered(query, 10, 100, filter, 1.0), expected));
        CHECK(same(ivf.search_filtered(query, 10, 16, filter), expected));
        truth.push_back(expected);
        graph.push_back(walked);
    }
    const double recall = recall_at_k(truth, graph, 10);
    std::cout << "filter + tombstones hnsw graph recall@10=" << recall << std::endl;
    CHECK(recall >= 0.95);
}

static void test_corrupt_tombstone() {
    FlatIndex flat(kDim, Metric::L2);
    const auto data = random_data(10, kDim, 7);
    for (std::size_t i = 0; i < 10; ++i) {
        flat.add(row(data, kDim, i));
    }
    save_index(flat, kFile);
    {
        std::fstream file(kFile, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(-1, std::ios::end);
        file.put(2);
        CHECK(file.good());
    }
    bool thrown = false;
    try {
        load_index(flat, kFile);
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    CHECK(thrown);
}

int main() {
    const auto training = random_data(2500, kDim, 1);
    const auto exact = [](const auto& index, auto query) { return index.search(query, 10); };
    const auto graph = [](const auto& index, auto query) { return index.search(query, 10, 100); };
    const auto probed = [](const auto& index, auto query) { return index.search(query, 10, 16); };

    test_lifecycle("flat", FlatIndex(kDim, Metric::L2), FlatIndex(2, Metric::L2), exact, 1.0);
    test_lifecycle("hnsw", HnswIndex(kDim, Metric::L2), HnswIndex(2, Metric::L2), graph, 0.95);

    IvfFlatIndex ivf(kDim, Metric::L2, 16);
    ivf.train(training);
    test_lifecycle("ivf", ivf, IvfFlatIndex(2, Metric::L2, 1), probed, 1.0);

    Sq8Index sq8(kDim, Metric::L2);
    sq8.train(training);
    test_lifecycle("sq8", sq8, Sq8Index(2, Metric::L2), exact, 0.90);

    IvfPqIndex pq(kDim, Metric::L2, 16, 4);
    pq.train(training);
    test_lifecycle("ivfpq", pq, IvfPqIndex(2, Metric::L2, 1, 1), probed, 0.20);

    test_hnsw_churn();
    test_filtered();
    test_corrupt_tombstone();
    std::filesystem::remove(kFile);
    std::cout << "All tests passed\n";
}