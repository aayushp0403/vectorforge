#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "vectorforge/batch.hpp"
#include "vectorforge/flat_index.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/ivf_flat_index.hpp"
#include "vectorforge/ivf_pq_index.hpp"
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
static py::class_<Bound<Index>> bind_common(py::module_& module, const char* name) {
    py::class_<Bound<Index>> type(module, name);
    type.def("add", &add<Index>, py::arg("vectors"));
    type.def("__len__", [](const Bound<Index>& self) { return self.index.size(); });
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

    auto ivf = bind_common<IvfFlatIndex>(module, "IvfFlatIndex");
    ivf.def(py::init([](std::size_t dim, std::size_t nlist, const std::string& metric) {
                return Bound<IvfFlatIndex>{dim, IvfFlatIndex(dim, parse_metric(metric), nlist)};
            }),
            py::arg("dim"), py::arg("nlist"), py::arg("metric") = "l2");
    ivf.def("train", &train<IvfFlatIndex>, py::arg("vectors"));
    bind_tunable(ivf, "nprobe");

    auto pq = bind_common<IvfPqIndex>(module, "IvfPqIndex");
    pq.def(py::init([](std::size_t dim, std::size_t nlist, std::size_t m,
                       const std::string& metric) {
               return Bound<IvfPqIndex>{dim, IvfPqIndex(dim, parse_metric(metric), nlist, m)};
           }),
           py::arg("dim"), py::arg("nlist"), py::arg("m"), py::arg("metric") = "l2");
    pq.def("train", &train<IvfPqIndex>, py::arg("vectors"));
    bind_tunable(pq, "nprobe");
}