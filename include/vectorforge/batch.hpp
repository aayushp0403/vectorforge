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

    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < std::min(threads, query_count); ++t) {
        pool.emplace_back(worker);
    }
    for (std::thread& thread : pool) {
        thread.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
    return results;
}

}