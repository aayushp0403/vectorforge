#pragma once

#include <cstdint>

namespace vectorforge {

struct Neighbor {
    std::uint32_t id;
    float distance;
};

struct Closer {
    bool operator()(const Neighbor& a, const Neighbor& b) const {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.id < b.id;
    }
};

}