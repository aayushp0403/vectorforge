#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vectorforge/neighbor.hpp"

namespace vectorforge {

enum class StepKind { EntryPoint, GreedyHop, Layer0Visit, FallbackScan };

struct TraceStep {
    int layer;
    std::int64_t from;
    std::uint32_t to;
    float distance;
    StepKind kind;
};

struct HnswTrace {
    std::vector<TraceStep> steps;
    std::size_t distance_evals = 0;
    bool used_fallback = false;
    std::vector<Neighbor> results;
};

struct IvfTrace {
    std::vector<Neighbor> probed_cells;
    std::vector<std::uint32_t> scanned_ids;
    std::size_t distance_evals = 0;
    std::vector<Neighbor> results;
};

}