#pragma once

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <span>

namespace vectorforge {

enum class Metric { L2, InnerProduct, Cosine };

inline bool valid_metric(Metric metric) {
    return metric == Metric::L2 || metric == Metric::InnerProduct || metric == Metric::Cosine;
}

inline float dot_scalar(std::span<const float> a, std::span<const float> b) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline float l2_squared_scalar(std::span<const float> a, std::span<const float> b) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

__attribute__((target("avx2,fma"))) inline float horizontal_sum(__m256 v) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

__attribute__((target("avx2,fma"))) inline float dot_avx2(std::span<const float> a,
                                                          std::span<const float> b) {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= a.size(); i += 16) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 8]), _mm256_loadu_ps(&b[i + 8]), sum1);
    }
    if (i + 8 <= a.size()) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), sum0);
        i += 8;
    }
    float sum = horizontal_sum(_mm256_add_ps(sum0, sum1));
    for (; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__attribute__((target("avx2,fma"))) inline float l2_squared_avx2(std::span<const float> a,
                                                                 std::span<const float> b) {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= a.size(); i += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(&a[i + 8]), _mm256_loadu_ps(&b[i + 8]));
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
    }
    if (i + 8 <= a.size()) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]));
        sum0 = _mm256_fmadd_ps(d, d, sum0);
        i += 8;
    }
    float sum = horizontal_sum(_mm256_add_ps(sum0, sum1));
    for (; i < a.size(); ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline bool has_avx2() {
    static const bool supported =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return supported;
}

inline float dot(std::span<const float> a, std::span<const float> b) {
    return has_avx2() ? dot_avx2(a, b) : dot_scalar(a, b);
}

inline float l2_squared(std::span<const float> a, std::span<const float> b) {
    return has_avx2() ? l2_squared_avx2(a, b) : l2_squared_scalar(a, b);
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

inline float prepared_distance(Metric metric, std::span<const float> a,
                               std::span<const float> b) {
    switch (metric) {
        case Metric::L2:
            return l2_squared(a, b);
        case Metric::InnerProduct:
            return -dot(a, b);
        case Metric::Cosine:
            return 1.0f - dot(a, b);
    }
    return 0.0f;
}

}