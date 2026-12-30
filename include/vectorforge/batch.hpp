#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "vectorforge/neighbor.hpp"

namespace vectorforge {

template <class Search>
std::vector<std::vector<Neighbor>> batch_search(std::size_t query_count, std::size_t threads,
                                                Search search) {
    if (threads == 0) {
        threads = std::max(1u, std::thread::hardware_concurrency());
    }

    std::vector<std::vector<Neighbor>> results(query_count);
    if (threads == 1 || query_count <= 1) {
        for (std::size_t q = 0; q < query_count; ++q) {
            results[q] = search(q);
        }
        return results;
    }

    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;

    const auto worker = [&] {
        try {
            for (std::size_t q = next++; q < query_count; q = next++) {
                results[q] = search(q);
            }
        } catch (...) {
            const std::lock_guard lock(error_mutex);
            error = std::current_exception();
        }
    };

    {
        std::vector<std::jthread> pool;
        const std::size_t count = std::min(threads, query_count);
        pool.reserve(count);
        for (std::size_t t = 0; t < count; ++t) {
            pool.emplace_back(worker);
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
    return results;
}

}