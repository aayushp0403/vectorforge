#include <cstddef>
#include <filesystem>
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
#include "vectorforge/serialization.hpp"
#include "vectorforge/sq8_index.hpp"
#include "vectorforge/vector_file.hpp"

using namespace vectorforge;

constexpr std::size_t kDim = 16;
constexpr std::size_t kCount = 1000;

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

template <class Index, class Search>
static void round_trip(Index& original, Index restored, const std::vector<float>& data,
                       const std::vector<float>& queries, Search search) {
    for (std::size_t i = 0; i < kCount; ++i) {
        original.add(row(data, i));
    }
    save_index(original, "test_io.idx");
    load_index(restored, "test_io.idx");
    CHECK(restored.size() == kCount);
    for (std::size_t q = 0; q < 20; ++q) {
        CHECK(same(search(original, row(queries, q)), search(restored, row(queries, q))));
    }
}

template <class Index>
static bool load_fails(Index index) {
    try {
        load_index(index, "test_io.idx");
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

int main() {
    const auto data = random_data(kCount, 1);
    const auto queries = random_data(20, 2);

    FlatIndex flat(kDim, Metric::L2);
    round_trip(flat, FlatIndex(2, Metric::L2), data, queries,
               [](const auto& index, auto q) { return index.search(q, 10); });

    HnswIndex hnsw(kDim, Metric::Cosine);
    round_trip(hnsw, HnswIndex(2, Metric::L2), data, queries,
               [](const auto& index, auto q) { return index.search(q, 10, 50); });

    IvfFlatIndex ivf(kDim, Metric::L2, 8);
    ivf.train(data);
    round_trip(ivf, IvfFlatIndex(2, Metric::L2, 1), data, queries,
               [](const auto& index, auto q) { return index.search(q, 10, 4); });

    Sq8Index sq8(kDim, Metric::InnerProduct);
    sq8.train(data);
    round_trip(sq8, Sq8Index(2, Metric::L2), data, queries,
               [](const auto& index, auto q) { return index.search(q, 10); });

    IvfPqIndex pq(kDim, Metric::L2, 8, 4);
    pq.train(data);
    round_trip(pq, IvfPqIndex(2, Metric::L2, 1, 1), data, queries,
               [](const auto& index, auto q) { return index.search(q, 10, 4); });

    CHECK(load_fails(FlatIndex(2, Metric::L2)));
    std::filesystem::resize_file("test_io.idx", std::filesystem::file_size("test_io.idx") / 2);
    CHECK(load_fails(IvfPqIndex(2, Metric::L2, 1, 1)));

    save_vectors("test_io.bin", kDim, data);
    {
        const MappedVectors mapped("test_io.bin");
        CHECK(mapped.size() == kCount && mapped.dim() == kDim);
        for (std::size_t i = 0; i < kCount; ++i) {
            for (std::size_t d = 0; d < kDim; ++d) {
                CHECK(mapped.row(i)[d] == row(data, i)[d]);
            }
        }
    }

    std::filesystem::remove("test_io.idx");
    std::filesystem::remove("test_io.bin");
    std::cout << "All tests passed\n";
}