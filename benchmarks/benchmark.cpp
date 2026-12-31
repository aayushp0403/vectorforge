#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "vectorforge/flat_index.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/ivf_flat_index.hpp"
#include "vectorforge/recall.hpp"

using namespace vectorforge;
using Clock = std::chrono::steady_clock;
using Results = std::vector<std::vector<Neighbor>>;

constexpr std::size_t kDim = 128;
constexpr std::size_t kQueries = 1000;
constexpr std::size_t kWarmup = 50;
constexpr std::size_t kTop = 10;

static std::vector<float> clustered_data(std::size_t count, unsigned seed) {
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

static std::span<const float> row(const std::vector<float>& data, std::size_t i) {
    return {data.data() + i * kDim, kDim};
}

static Results ground_truth(const std::vector<float>& data, const std::vector<float>& queries) {
    const std::size_t count = data.size() / kDim;
    Results truth;
    std::vector<Neighbor> all(count);
    for (std::size_t q = 0; q < kQueries; ++q) {
        for (std::size_t i = 0; i < count; ++i) {
            all[i] = {static_cast<std::uint32_t>(i), l2_squared(row(queries, q), row(data, i))};
        }
        std::partial_sort(all.begin(), all.begin() + kTop, all.end(), Closer{});
        truth.emplace_back(all.begin(), all.begin() + kTop);
    }
    return truth;
}

static PROCESS_MEMORY_COUNTERS memory() {
    PROCESS_MEMORY_COUNTERS counters{};
    GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters));
    return counters;
}

static double to_mb(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static double percentile(const std::vector<double>& sorted, double p) {
    const auto rank = static_cast<std::size_t>(std::ceil(p * static_cast<double>(sorted.size())));
    return sorted[rank == 0 ? 0 : rank - 1];
}

struct Run {
    std::string index;
    std::size_t count;
    double build_seconds;
    double baseline_mb;
    const std::vector<float>& queries;
    const Results& truth;
    std::ofstream& csv;
};

template <class Search>
static void measure(const Run& run, std::size_t param, Search search) {
    for (std::size_t q = 0; q < kWarmup; ++q) {
        static_cast<void>(search(row(run.queries, q)));
    }

    Results found;
    std::vector<double> latencies;
    found.reserve(kQueries);
    latencies.reserve(kQueries);

    for (std::size_t q = 0; q < kQueries; ++q) {
        const auto start = Clock::now();
        found.push_back(search(row(run.queries, q)));
        latencies.push_back(seconds_since(start) * 1000.0);
    }

    double total_ms = 0.0;
    for (const double ms : latencies) {
        total_ms += ms;
    }
    std::sort(latencies.begin(), latencies.end());

    const double recall = recall_at_k(run.truth, found, kTop);
    const double qps = 1000.0 * static_cast<double>(kQueries) / total_ms;
    const double avg_ms = total_ms / static_cast<double>(kQueries);
    const double peak_mb = to_mb(memory().PeakWorkingSetSize);

    run.csv << run.index << ',' << run.count << ',' << param << ',' << recall << ',' << qps << ','
            << avg_ms << ',' << percentile(latencies, 0.50) << ','
            << percentile(latencies, 0.95) << ',' << percentile(latencies, 0.99) << ','
            << run.build_seconds << ',' << peak_mb << ',' << peak_mb - run.baseline_mb << '\n';

    std::cout << run.index << " n=" << run.count << " param=" << param << " recall@10=" << recall
              << " qps=" << qps << " avg_ms=" << avg_ms << " build_s=" << run.build_seconds
              << std::endl;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: benchmark <flat|hnsw|ivf> <count> <output.csv>\n";
        return 1;
    }

    try {
        const std::string index = argv[1];
        const std::size_t count = std::stoul(argv[2]);
        const std::filesystem::path path = argv[3];
        if (count < kTop) {
            std::cerr << "count is too small\n";
            return 1;
        }

        const auto data = clustered_data(count, 1);
        const auto queries = clustered_data(kQueries, 2);
        const auto truth = ground_truth(data, queries);

        const bool header =
            !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
        std::ofstream csv(path, std::ios::app);
        if (!csv) {
            std::cerr << "cannot open output file\n";
            return 1;
        }
        if (header) {
            csv << "index,count,param,recall_at_10,qps,avg_ms,p50_ms,p95_ms,p99_ms,build_s,"
                   "peak_ram_mb,index_ram_mb\n";
        }

        const double baseline_mb = to_mb(memory().WorkingSetSize);
        const auto start = Clock::now();

        if (index == "flat") {
            FlatIndex flat(kDim, Metric::L2);
            for (std::size_t i = 0; i < count; ++i) {
                flat.add(row(data, i));
            }
            const Run run{index, count, seconds_since(start), baseline_mb, queries, truth, csv};
            measure(run, 0, [&](std::span<const float> q) { return flat.search(q, kTop); });
        } else if (index == "hnsw") {
            HnswIndex hnsw(kDim, Metric::L2);
            for (std::size_t i = 0; i < count; ++i) {
                hnsw.add(row(data, i));
            }
            const Run run{index, count, seconds_since(start), baseline_mb, queries, truth, csv};
            for (const std::size_t ef : {10u, 50u, 100u, 200u}) {
                measure(run, ef,
                        [&](std::span<const float> q) { return hnsw.search(q, kTop, ef); });
            }
        } else if (index == "ivf") {
            const auto nlist =
                static_cast<std::size_t>(std::sqrt(static_cast<double>(count)));
            IvfFlatIndex ivf(kDim, Metric::L2, nlist);
            ivf.train(data);
            for (std::size_t i = 0; i < count; ++i) {
                ivf.add(row(data, i));
            }
            const Run run{index, count, seconds_since(start), baseline_mb, queries, truth, csv};
            for (const std::size_t nprobe : {1u, 4u, 16u, 64u}) {
                measure(run, nprobe,
                        [&](std::span<const float> q) { return ivf.search(q, kTop, nprobe); });
            }
        } else {
            std::cerr << "unknown index\n";
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
    return 0;
}