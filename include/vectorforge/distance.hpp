#pragma once

#include <cmath>
#include <cstddef>
#include <span>

namespace vectorforge {

enum class Metric { L2, InnerProduct, Cosine };

inline float dot(std::span<const float> a, std::span<const float> b) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline float l2_squared(std::span<const float> a, std::span<const float> b) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline float cosine_distance(std::span<const float> a, std::span<const float> b) {
    const float norms = std::sqrt(dot(a, a)) * std::sqrt(dot(b, b));
    if (norms == 0.0f) {
        return 1.0f;
    }
    return 1.0f - dot(a, b) / norms;
}

inline float distance(Metric metric, std::span<const float> a, std::span<const float> b) {
    switch (metric) {
        case Metric::L2:
            return l2_squared(a, b);
        case Metric::InnerProduct:
            return -dot(a, b);
        case Metric::Cosine:
            return cosine_distance(a, b);
    }
    return 0.0f;
}

}