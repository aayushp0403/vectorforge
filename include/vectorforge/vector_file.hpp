#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>

#include "vectorforge/mapped_file.hpp"

namespace vectorforge {

struct VectorFileHeader {
    std::uint64_t magic;
    std::uint64_t dim;
    std::uint64_t count;
    std::uint64_t reserved[5];
};

constexpr std::uint64_t kVectorMagic = 0x3143455646;

inline void save_vectors(const std::filesystem::path& path, std::size_t dim,
                         std::span<const float> data) {
    if (dim == 0 || data.size() % dim != 0) {
        throw std::invalid_argument("invalid vector data");
    }
    const VectorFileHeader header{kVectorMagic, dim, data.size() / dim, {}};
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size_bytes()));
    out.flush();
    if (!out) {
        throw std::runtime_error("cannot write vector file");
    }
}

class MappedVectors {
public:
    explicit MappedVectors(const std::filesystem::path& path) : file_(path) {
        const auto bytes = file_.bytes();
        VectorFileHeader header{};
        if (bytes.size() < sizeof(header)) {
            throw std::runtime_error("vector file is truncated");
        }
        std::memcpy(&header, bytes.data(), sizeof(header));
        const std::size_t payload = bytes.size() - sizeof(header);
        if (header.magic != kVectorMagic || header.dim == 0 || payload % sizeof(float) != 0 ||
            header.count > std::numeric_limits<std::uint64_t>::max() / header.dim ||
            header.count * header.dim != payload / sizeof(float)) {
            throw std::runtime_error("invalid vector file");
        }
        dim_ = header.dim;
        data_ = {reinterpret_cast<const float*>(bytes.data() + sizeof(header)),
                 payload / sizeof(float)};
    }

    std::size_t dim() const { return dim_; }

    std::size_t size() const { return data_.size() / dim_; }

    std::span<const float> data() const { return data_; }

    std::span<const float> row(std::size_t i) const { return data_.subspan(i * dim_, dim_); }

private:
    MappedFile file_;
    std::size_t dim_ = 0;
    std::span<const float> data_;
};

}