#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl/filesystem.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "vectorforge/batch.hpp"
#include "vectorforge/bitset.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/ivf_flat_index.hpp"
#include "vectorforge/ivf_pq_index.hpp"
#include "vectorforge/serialization.hpp"
#include "vectorforge/sq8_index.hpp"

namespace py = pybind11;
using namespace vectorforge;
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

template <class Index>
struct Bound {
    std::size_t dim;
    Index index;

    std::size_t rows(const FloatArray& array) const {
        if (array.ndim() != 2 || static_cast<std::size_t>(array.shape(1)) != dim) {
            throw std::invalid_argument("expected an array of shape (n, dim)");
        }
        return static_cast<std::size_t>(array.shape(0));
    }
};

static Metric parse_metric(const std::string& name) {
    if (name == "l2") {
        return Metric::L2;
    }
    if (name == "ip") {
        return Metric::InnerProduct;
    }
    if (name == "cosine") {
        return Metric::Cosine;
    }
    throw std::invalid_argument("metric must be l2, ip or cosine");
}

static Bitset to_bitset(const py::array& mask, std::size_t length) {
    if (mask.dtype().kind() != 'b' || mask.ndim() != 1 ||
        static_cast<std::size_t>(mask.shape(0)) != length) {
        throw std::invalid_argument("mask must be a 1D boolean array of length len(index)");
    }
    const auto values = mask.unchecked<bool, 1>();
    Bitset filter(length);
    for (std::size_t i = 0; i < length; ++i) {
        if (values(static_cast<py::ssize_t>(i))) {
            filter.set(i);
        }
    }
    return filter;
}

template <class Index>
static void add(Bound<Index>& self, const FloatArray& vectors) {
    const std::size_t count = self.rows(vectors);
    const float* data = vectors.data();
    const py::gil_scoped_release release;
    for (std::size_t i = 0; i < count; ++i) {
        self.index.add({data + i * self.dim, self.dim});
    }
}

template <class Index>
static void train(Bound<Index>& self, const FloatArray& vectors) {
    const std::size_t count = self.rows(vectors);
    const float* data = vectors.data();
    const py::gil_scoped_release release;
    self.index.train(std::span<const float>(data, count * self.dim));
}

template <class Search>
static py::tuple search_all(std::size_t queries, std::size_t k, std::size_t threads,
                            Search search) {
    std::vector<std::vector<Neighbor>> results;
    {
        const py::gil_scoped_release release;
        results = batch_search(queries, threads, search);
    }

    const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(queries),
                                         static_cast<py::ssize_t>(k)};
    py::array_t<float> distances(shape);
    py::array_t<std::int64_t> ids(shape);
    auto d = distances.mutable_unchecked<2>();
    auto n = ids.mutable_unchecked<2>();
    for (std::size_t q = 0; q < queries; ++q) {
        for (std::size_t i = 0; i < k; ++i) {
            const bool found = i < results[q].size();
            d(q, i) = found ? results[q][i].distance : 0.0f;
            n(q, i) = found ? static_cast<std::int64_t>(results[q][i].id) : -1;
        }
    }
    return py::make_tuple(distances, ids);
}
template <class Index>
static std::uint32_t checked_id(const Bound<Index>& self, std::int64_t id) {
    if (id < 0 || static_cast<std::size_t>(id) >= self.index.size()) {
        throw py::index_error("id out of range");
    }
    return static_cast<std::uint32_t>(id);
}

template <class Index>
static std::size_t remove_ids(Bound<Index>& self, const py::object& ids) {
    const py::array values = py::array::ensure(ids);
    if (!values || values.ndim() != 1 ||
        (values.size() > 0 && values.dtype().kind() != 'i' && values.dtype().kind() != 'u')) {
        throw std::invalid_argument("ids must be a 1D sequence of integers");
    }
    const auto converted = py::array_t<std::int64_t, py::array::forcecast>::ensure(values);
    const auto view = converted.template unchecked<1>();

    std::vector<std::uint32_t> checked;
    for (py::ssize_t i = 0; i < view.shape(0); ++i) {
        checked.push_back(checked_id(self, view(i)));
    }
    std::size_t removed = 0;
    for (const std::uint32_t id : checked) {
        removed += self.index.remove(id) ? 1 : 0;
    }
    return removed;
}
template <class Index>
static py::class_<Bound<Index>> bind_common(py::module_& module, const char* name) {
    py::class_<Bound<Index>> type(module, name);
    type.def("add", &add<Index>, py::arg("vectors"));
    type.def("__len__", [](const Bound<Index>& self) { return self.index.size(); });
    type.def_property_readonly("dim", [](const Bound<Index>& self) { return self.dim; });
    type.def(
        "save",
        [](Bound<Index>& self, const std::filesystem::path& path) {
            const py::gil_scoped_release release;
            save_index(self.index, path);
        },
        py::arg("path"));
    type.def(
        "load",
        [](Bound<Index>& self, const std::filesystem::path& path) {
            const py::gil_scoped_release release;
            load_index(self.index, path);
            self.dim = self.index.dim();
        },
        py::arg("path"));
    type.def(
        "remove",
        [](Bound<Index>& self, std::int64_t id) {
            return self.index.remove(checked_id(self, id));
        },
        py::arg("id"));
    type.def("remove_ids", &remove_ids<Index>, py::arg("ids"));
    type.def(
        "is_deleted",
        [](const Bound<Index>& self, std::int64_t id) {
            return self.index.is_deleted(checked_id(self, id));
        },
        py::arg("id"));
    type.def_property_readonly("active_size", [](const Bound<Index>& self) {
        return self.index.active_size();
    });
    type.def_property_readonly("deleted_count", [](const Bound<Index>& self) {
        return self.index.deleted_count();
    });
    return type;
}

template <class Index>
static void bind_exact(py::class_<Bound<Index>>& type) {
    type.def(
        "search",
        [](const Bound<Index>& self, const FloatArray& queries, std::size_t k,
           std::size_t threads) {
            const std::size_t count = self.rows(queries);
            const float* data = queries.data();
            return search_all(count, k, threads, [&](std::size_t q) {
                return self.index.search({data + q * self.dim, self.dim}, k);
            });
        },
        py::arg("queries"), py::arg("k"), py::arg("threads") = 1);
}

template <class Index>
static void bind_tunable(py::class_<Bound<Index>>& type, const char* parameter) {
    type.def(
        "search",
        [](const Bound<Index>& self, const FloatArray& queries, std::size_t k, std::size_t value,
           std::size_t threads) {
            const std::size_t count = self.rows(queries);
            const float* data = queries.data();
            return search_all(count, k, threads, [&](std::size_t q) {
                return self.index.search({data + q * self.dim, self.dim}, k, value);
            });
        },
        py::arg("queries"), py::arg("k"), py::arg(parameter), py::arg("threads") = 1);
}

PYBIND11_MODULE(vectorforge, module) {
    auto flat = bind_common<FlatIndex>(module, "FlatIndex");
    flat.def(py::init([](std::size_t dim, const std::string& metric) {
                 return Bound<FlatIndex>{dim, FlatIndex(dim, parse_metric(metric))};
             }),
             py::arg("dim"), py::arg("metric") = "l2");
    bind_exact(flat);
    flat.def(
        "search_filtered",
        [](const Bound<FlatIndex>& self, const FloatArray& queries, std::size_t k,
           const py::array& mask, std::size_t threads) {
            const std::size_t count = self.rows(queries);
            const float* data = queries.data();
            const Bitset filter = to_bitset(mask, self.index.size());
            return search_all(count, k, threads, [&](std::size_t q) {
                return self.index.search_filtered({data + q * self.dim, self.dim}, k, filter);
            });
        },
        py::arg("queries"), py::arg("k"), py::arg("mask"), py::arg("threads") = 1);

    auto sq8 = bind_common<Sq8Index>(module, "Sq8Index");
    sq8.def(py::init([](std::size_t dim, const std::string& metric) {
                return Bound<Sq8Index>{dim, Sq8Index(dim, parse_metric(metric))};
            }),
            py::arg("dim"), py::arg("metric") = "l2");
    sq8.def("train", &train<Sq8Index>, py::arg("vectors"));
    bind_exact(sq8);

    auto hnsw = bind_common<HnswIndex>(module, "HnswIndex");
    hnsw.def(py::init([](std::size_t dim, const std::string& metric, std::size_t m,
                         std::size_t ef_construction) {
                 return Bound<HnswIndex>{
                     dim, HnswIndex(dim, parse_metric(metric), m, ef_construction)};
             }),
             py::arg("dim"), py::arg("metric") = "l2", py::arg("m") = 16,
             py::arg("ef_construction") = 200);
    bind_tunable(hnsw, "ef_search");
    hnsw.def(
        "search_filtered",
        [](const Bound<HnswIndex>& self, const FloatArray& queries, std::size_t k,
           std::size_t ef_search, const py::array& mask, double brute_force_below,
           std::size_t threads) {
            const std::size_t count = self.rows(queries);
            const float* data = queries.data();
            const Bitset filter = to_bitset(mask, self.index.size());
            return search_all(count, k, threads, [&](std::size_t q) {
                return self.index.search_filtered({data + q * self.dim, self.dim}, k, ef_search,
                                                  filter, brute_force_below);
            });
        },
        py::arg("queries"), py::arg("k"), py::arg("ef_search"), py::arg("mask"),
        py::arg("brute_force_below") = 0.05, py::arg("threads") = 1);

    auto ivf = bind_common<IvfFlatIndex>(module, "IvfFlatIndex");
    ivf.def(py::init([](std::size_t dim, std::size_t nlist, const std::string& metric) {
                return Bound<IvfFlatIndex>{dim, IvfFlatIndex(dim, parse_metric(metric), nlist)};
            }),
            py::arg("dim"), py::arg("nlist"), py::arg("metric") = "l2");
    ivf.def("train", &train<IvfFlatIndex>, py::arg("vectors"));
    bind_tunable(ivf, "nprobe");
    ivf.def(
        "search_filtered",
        [](const Bound<IvfFlatIndex>& self, const FloatArray& queries, std::size_t k,
           std::size_t nprobe, const py::array& mask, std::size_t threads) {
            const std::size_t count = self.rows(queries);
            const float* data = queries.data();
            const Bitset filter = to_bitset(mask, self.index.size());
            return search_all(count, k, threads, [&](std::size_t q) {
                return self.index.search_filtered({data + q * self.dim, self.dim}, k, nprobe,
                                                  filter);
            });
        },
        py::arg("queries"), py::arg("k"), py::arg("nprobe"), py::arg("mask"),
        py::arg("threads") = 1);

    auto pq = bind_common<IvfPqIndex>(module, "IvfPqIndex");
    pq.def(py::init([](std::size_t dim, std::size_t nlist, std::size_t m,
                       const std::string& metric) {
               return Bound<IvfPqIndex>{dim, IvfPqIndex(dim, parse_metric(metric), nlist, m)};
           }),
           py::arg("dim"), py::arg("nlist"), py::arg("m"), py::arg("metric") = "l2");
    pq.def("train", &train<IvfPqIndex>, py::arg("vectors"));
    bind_tunable(pq, "nprobe");
}