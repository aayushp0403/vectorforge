#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "vectorforge/quant_common.hpp"
#include "vectorforge/tombstones.hpp"

namespace vectorforge {

__attribute__((target("avx2,fma"))) inline __m256 sq8_decode8(const std::uint8_t* code,
                                                              const float* min,
                                                              const float* step) {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code));
    const __m256 values = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
    return _mm256_fmadd_ps(values, _mm256_loadu_ps(step), _mm256_loadu_ps(min));
}

__attribute__((target("avx2,fma"))) inline float sq8_l2_avx2(const float* query,
                                                             const std::uint8_t* code,
                                                             const float* min, const float* step,
                                                             std::size_t dim) {
    __m256 sum = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(query + i),
                                       sq8_decode8(code + i, min + i, step + i));
        sum = _mm256_fmadd_ps(d, d, sum);
    }
    float total = horizontal_sum(sum);
    for (; i < dim; ++i) {
        const float d = query[i] - (min[i] + step[i] * code[i]);
        total += d * d;
    }
    return total;
}

__attribute__((target("avx2,fma"))) inline float sq8_dot_avx2(const float* query,
                                                              const std::uint8_t* code,
                                                              const float* min, const float* step,
                                                              std::size_t dim) {
    __m256 sum = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(query + i),
                              sq8_decode8(code + i, min + i, step + i), sum);
    }
    float total = horizontal_sum(sum);
    for (; i < dim; ++i) {
        total += query[i] * (min[i] + step[i] * code[i]);
    }
    return total;
}

class Sq8Index {
public:
    static constexpr std::uint32_t kTypeId = 4;

    Sq8Index(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
        if (dim == 0) {
            throw std::invalid_argument("dim must be positive");
        }
    }

    std::size_t dim() const { return dim_; }

    std::size_t size() const { return codes_.size() / dim_; }

    bool remove(std::uint32_t id) { return tombstones_.remove(id); }

    bool is_deleted(std::uint32_t id) const { return tombstones_.contains(id); }

    std::size_t deleted_count() const { return tombstones_.count(); }

    std::size_t active_size() const { return size() - deleted_count(); }

    std::size_t memory_bytes() const {
        return codes_.size() + size() + (min_.size() + step_.size()) * sizeof(float);
    }

    void train(std::span<const float> data) {
        if (!codes_.empty()) {
            throw std::logic_error("cannot retrain a filled index");
        }
        if (data.empty() || data.size() % dim_ != 0) {
            throw std::invalid_argument("invalid training data");
        }
        min_ = prepare_vector(metric_, data.first(dim_));
        std::vector<float> max = min_;
        for (std::size_t i = dim_; i < data.size(); i += dim_) {
            const auto row = prepare_vector(metric_, data.subspan(i, dim_));
            for (std::size_t d = 0; d < dim_; ++d) {
                min_[d] = std::min(min_[d], row[d]);
                max[d] = std::max(max[d], row[d]);
            }
        }
        step_.resize(dim_);
        for (std::size_t d = 0; d < dim_; ++d) {
            step_[d] = (max[d] - min_[d]) / 255.0f;
        }
    }

    std::uint32_t add(std::span<const float> vector) {
        check_ready(vector);
        const auto id = static_cast<std::uint32_t>(size());
        const auto row = prepare_vector(metric_, vector);
        for (std::size_t d = 0; d < dim_; ++d) {
            const float level = step_[d] > 0.0f ? (row[d] - min_[d]) / step_[d] : 0.0f;
            codes_.push_back(
                static_cast<std::uint8_t>(std::clamp(std::round(level), 0.0f, 255.0f)));
        }
        tombstones_.append();
        return id;
    }

    std::vector<Neighbor> search(std::span<const float> query, std::size_t k) const {
        check_ready(query);
        if (active_size() == 0) {
            return {};
        }
        const auto prepared = prepare_vector(metric_, query);
        const bool pruned = tombstones_.count() > 0;
        TopK top(k);
        for (std::size_t i = 0; i < size(); ++i) {
            if (pruned && tombstones_.test(i)) {
                continue;
            }
            top.push(static_cast<std::uint32_t>(i), score(prepared, codes_.data() + i * dim_));
        }
        return top.take();
    }

    bool valid() const {
        if (dim_ == 0 || !valid_metric(metric_)) {
            return false;
        }
        if (min_.empty()) {
            return step_.empty() && codes_.empty() && tombstones_.valid(0);
        }
        return min_.size() == dim_ && step_.size() == dim_ && codes_.size() % dim_ == 0 &&
               tombstones_.valid(size());
    }

    template <class Archive>
    void serialize(Archive& archive) {
        archive(dim_, metric_, min_, step_, codes_, tombstones_);
    }

private:
    float score(const std::vector<float>& query, const std::uint8_t* code) const {
        if (has_avx2()) {
            if (metric_ == Metric::L2) {
                return sq8_l2_avx2(query.data(), code, min_.data(), step_.data(), dim_);
            }
            const float product =
                sq8_dot_avx2(query.data(), code, min_.data(), step_.data(), dim_);
            return metric_ == Metric::Cosine ? 1.0f - product : -product;
        }
        float sum = 0.0f;
        for (std::size_t d = 0; d < dim_; ++d) {
            const float value = min_[d] + step_[d] * code[d];
            if (metric_ == Metric::L2) {
                const float diff = query[d] - value;
                sum += diff * diff;
            } else {
                sum += query[d] * value;
            }
        }
        if (metric_ == Metric::L2) {
            return sum;
        }
        return metric_ == Metric::Cosine ? 1.0f - sum : -sum;
    }

    void check_ready(std::span<const float> vector) const {
        if (min_.empty()) {
            throw std::logic_error("index is not trained");
        }
        if (vector.size() != dim_) {
            throw std::invalid_argument("dimension mismatch");
        }
    }

    std::size_t dim_;
    Metric metric_;
    std::vector<float> min_;
    std::vector<float> step_;
    std::vector<std::uint8_t> codes_;
    Tombstones tombstones_;
};

}