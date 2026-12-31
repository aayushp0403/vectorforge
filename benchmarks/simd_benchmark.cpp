#include <chrono>
#include <cstddef>
#include <iostream>
#include <random>
#include <span>
#include <thread>
#include <vector>

#include "vectorforge/batch.hpp"
#include "vectorforge/distance.hpp"
#include "vectorforge/flat_index.hpp"

using namespace vectorforge;
using Clock = std::chrono::steady_clock;

static std::vector<float> random_data(std::size_t size, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> data(size);
    for (float& x : data) {
        x = uniform(rng);
    }
    return data;
}

template <class Kernel>
static double nanoseconds(const std::vector<float>& data, std::size_t dim, Kernel kernel) {
    const std::size_t rows = data.size() / dim;
    const std::span<const float> query(data.data(), dim);
    float total = 0.0f;
    const auto start = Clock::now();
    for (int repeat = 0; repeat < 200; ++repeat) {
        for (std::size_t i = 0; i < rows; ++i) {
            total += kernel(query, std::span<const float>(data.data() + i * dim, dim));
        }
    }
    const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
    volatile float sink = total;
    static_cast<void>(sink);
    return elapsed.count() / (200.0 * static_cast<double>(rows));
}

int main() {
    if (!has_avx2()) {
        std::cout << "AVX2 not available\n";
        return 0;
    }

    for (const std::size_t dim : {128u, 768u}) {
        const auto data = random_data(1000 * dim, 1);
        const double l2_s = nanoseconds(data, dim, l2_squared_scalar);
        const double l2_v = nanoseconds(data, dim, l2_squared_avx2);
        const double dot_s = nanoseconds(data, dim, dot_scalar);
        const double dot_v = nanoseconds(data, dim, dot_avx2);
        std::cout << "dim=" << dim << " l2 scalar=" << l2_s << "ns avx2=" << l2_v
                  << "ns speedup=" << l2_s / l2_v << "\n";
        std::cout << "dim=" << dim << " dot scalar=" << dot_s << "ns avx2=" << dot_v
                  << "ns speedup=" << dot_s / dot_v << "\n";
    }

    const std::size_t dim = 128;
    const auto data = random_data(100000 * dim, 1);
    const auto queries = random_data(400 * dim, 2);
    FlatIndex index(dim, Metric::L2);
    for (std::size_t i = 0; i < 100000; ++i) {
        index.add({data.data() + i * dim, dim});
    }

    for (const std::size_t threads : {1u, 2u, 4u, std::thread::hardware_concurrency()}) {
        const auto start = Clock::now();
        const auto results = batch_search(400, threads, [&](std::size_t q) {
            return index.search({queries.data() + q * dim, dim}, 10);
        });
        const std::chrono::duration<double> elapsed = Clock::now() - start;
        std::cout << "threads=" << threads
                  << " flat_qps=" << static_cast<double>(results.size()) / elapsed.count() << "\n";
    }
}