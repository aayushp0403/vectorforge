#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "vectorforge/mapped_file.hpp"

namespace vectorforge {

constexpr std::uint32_t kIndexMagic = 0x33494656;

class Writer {
public:
    explicit Writer(std::ofstream& out) : out_(out) {}

    template <class... Ts>
    void operator()(Ts&... values) {
        (write(values), ...);
    }

private:
    void put(const void* source, std::size_t size) {
        out_.write(static_cast<const char*>(source), static_cast<std::streamsize>(size));
    }

    template <class T>
    void write(T& value) {
        if constexpr (std::is_trivially_copyable_v<T>) {
            put(&value, sizeof(T));
        } else {
            value.serialize(*this);
        }
    }

    template <class T, class A>
    void write(std::vector<T, A>& values) {
        std::uint64_t count = values.size();
        put(&count, sizeof(count));
        if constexpr (std::is_trivially_copyable_v<T>) {
            put(values.data(), values.size() * sizeof(T));
        } else {
            for (T& value : values) {
                write(value);
            }
        }
    }

    std::ofstream& out_;
};

class Reader {
public:
    explicit Reader(std::span<const std::byte> data) : data_(data) {}

    template <class... Ts>
    void operator()(Ts&... values) {
        (read(values), ...);
    }

    bool done() const { return data_.empty(); }

private:
    void take(void* target, std::size_t size) {
        if (size > data_.size()) {
            throw std::runtime_error("index file is truncated");
        }
        if (size > 0) {
            std::memcpy(target, data_.data(), size);
            data_ = data_.subspan(size);
        }
    }

    template <class T>
    void read(T& value) {
        if constexpr (std::is_trivially_copyable_v<T>) {
            take(&value, sizeof(T));
        } else {
            value.serialize(*this);
        }
    }

    template <class T, class A>
    void read(std::vector<T, A>& values) {
        std::uint64_t count = 0;
        take(&count, sizeof(count));
        const std::size_t smallest = std::is_trivially_copyable_v<T> ? sizeof(T) : 8;
        if (count > data_.size() / smallest) {
            throw std::runtime_error("index file is corrupt");
        }
        values.resize(static_cast<std::size_t>(count));
        if constexpr (std::is_trivially_copyable_v<T>) {
            take(values.data(), values.size() * sizeof(T));
        } else {
            for (T& value : values) {
                read(value);
            }
        }
    }

    std::span<const std::byte> data_;
};

template <class Index>
void save_index(Index& index, const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot create index file");
    }
    Writer writer(out);
    std::uint32_t magic = kIndexMagic;
    std::uint32_t type = Index::kTypeId;
    writer(magic, type);
    index.serialize(writer);
    out.flush();
    if (!out) {
        throw std::runtime_error("cannot write index file");
    }
}

template <class Index>
void load_index(Index& index, const std::filesystem::path& path) {
    const MappedFile file(path);
    Reader reader(file.bytes());
    std::uint32_t magic = 0;
    std::uint32_t type = 0;
    reader(magic, type);
    if (magic != kIndexMagic || type != Index::kTypeId) {
        throw std::runtime_error("wrong index file type");
    }
    Index loaded = index;
    loaded.serialize(reader);
    if (!reader.done() || !loaded.valid()) {
        throw std::runtime_error("index file is corrupt");
    }
    index = std::move(loaded);
}

}