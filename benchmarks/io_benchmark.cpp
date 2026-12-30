#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <random>
#include <span>
#include <vector>

#include "vectorforge/batch.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/ivf_pq_index.hpp"
#include "vectorforge/recall.hpp"
#include "vectorforge/serialization.hpp"
#include "vectorforge/vector_file.hpp"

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

static double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static double megabytes(double bytes) { return bytes / (1024.0 * 1024.0); }

int main() {
    std::filesystem::create_directories("data");
    const auto data = clustered(kCount, 1);
    const auto queries = clustered(kQueries, 2);
    const auto row = [&](std::size_t i) {
        return std::span<const float>(data).subspan(i * kDim, kDim);
    };
    const auto query = [&](std::size_t q) {
        return std::span<const float>(queries).subspan(q * kDim, kDim);
    };

    HnswIndex hnsw(kDim, Metric::L2);
    auto start = Clock::now();
    for (std::size_t i = 0; i < kCount; ++i) {
        hnsw.add(row(i));
    }
    const double build_ms = ms_since(start);

    start = Clock::now();
    save_index(hnsw, "data/hnsw.idx");
    const double save_ms = ms_since(start);

    HnswIndex loaded(kDim, Metric::L2);
    start = Clock::now();
    load_index(loaded, "data/hnsw.idx");
    std::cout << "hnsw build_ms=" << build_ms << " save_ms=" << save_ms
              << " load_ms=" << ms_since(start) << " file_mb="
              << megabytes(static_cast<double>(std::filesystem::file_size("data/hnsw.idx")))
              << "\n";

    save_vectors("data/vectors.bin", kDim, data);
    start = Clock::now();
    const MappedVectors mapped("data/vectors.bin");
    std::cout << "mmap open_ms=" << ms_since(start) << "\n";

    IvfPqIndex pq(kDim, Metric::L2, 316, 32);
    pq.train(data);
    for (std::size_t i = 0; i < kCount; ++i) {
        pq.add(row(i));
    }

    const auto truth = batch_search(kQueries, 0, [&](std::size_t q) {
        TopK top(10);
        for (std::size_t i = 0; i < mapped.size(); ++i) {
            top.push(static_cast<std::uint32_t>(i), l2_squared(query(q), mapped.row(i)));
        }
        return top.take();
    });

    std::vector<std::vector<Neighbor>> found;
    start = Clock::now();
    for (std::size_t q = 0; q < kQueries; ++q) {
        found.push_back(
            rerank(Metric::L2, query(q), pq.search(query(q), 100, 16), mapped.data(), 10));
    }
    const double search_ms = ms_since(start);

    std::cout << "ivfpq_mmap_rerank recall@10=" << recall_at_k(truth, found, 10)
              << " qps=" << 1000.0 * kQueries / search_ms
              << " index_ram_mb=" << megabytes(static_cast<double>(pq.memory_bytes())) << "\n";
}