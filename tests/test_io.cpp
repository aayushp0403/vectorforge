#include <cstddef>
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

static void patch(std::streamoff offset, std::ios::seekdir from, std::uint32_t value) {
    std::fstream file("test_io.idx", std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(offset, from);
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
    CHECK(file.good());
}

static void append_bytes(const char* path, std::size_t count) {
    std::ofstream file(path, std::ios::binary | std::ios::app);
    for (std::size_t i = 0; i < count; ++i) {
        file.put('x');
    }
}

static bool mapping_fails() {
    try {
        const MappedVectors mapped("test_io.bin");
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

static void test_corrupt_indexes(const std::vector<float>& data) {
    FlatIndex flat(kDim, Metric::L2);
    HnswIndex hnsw(kDim, Metric::L2);
    IvfPqIndex pq(kDim, Metric::L2, 8, 4);
    pq.train(data);
    for (std::size_t i = 0; i < kCount; ++i) {
        flat.add(row(data, i));
        hnsw.add(row(data, i));
        pq.add(row(data, i));
    }

    save_index(flat, "test_io.idx");
    append_bytes("test_io.idx", 1);
    CHECK(load_fails(FlatIndex(2, Metric::L2)));

    save_index(flat, "test_io.idx");
    patch(16, std::ios::beg, 99);
    CHECK(load_fails(FlatIndex(2, Metric::L2)));

    save_index(hnsw, "test_io.idx");
    patch(44, std::ios::beg, 0xFFFFFFFF);
    CHECK(load_fails(HnswIndex(2, Metric::L2)));

    save_index(hnsw, "test_io.idx");
    patch(-4, std::ios::end, 0xFFFFFFFF);
    CHECK(load_fails(HnswIndex(2, Metric::L2)));

    save_index(pq, "test_io.idx");
    patch(36, std::ios::beg, 3);
    CHECK(load_fails(IvfPqIndex(2, Metric::L2, 1, 1)));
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

    for (const std::size_t extra : {1u, 4u}) {
        save_vectors("test_io.bin", kDim, data);
        append_bytes("test_io.bin", extra);
        CHECK(mapping_fails());
    }
    test_corrupt_indexes(data);

    std::filesystem::remove("test_io.idx");
    std::filesystem::remove("test_io.bin");
    std::cout << "All tests passed\n";
}