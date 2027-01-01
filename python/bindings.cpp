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
#include <algorithm>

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
static std::span<const float> single_query(const FloatArray& query, std::size_t dim) {
    if (query.ndim() != 1 || static_cast<std::size_t>(query.shape(0)) != dim) {
        throw std::invalid_argument("expected a 1D query of length dim");
    }
    return {query.data(), dim};
}

static py::list to_list(const std::vector<std::uint32_t>& values) {
    py::list result;
    for (const std::uint32_t value : values) {
        result.append(value);
    }
    return result;
}

static void put_results(py::dict& out, const std::vector<Neighbor>& results) {
    const auto count = static_cast<py::ssize_t>(results.size());
    py::array_t<std::int64_t> ids(count);
    py::array_t<float> distances(count);
    auto n = ids.mutable_unchecked<1>();
    auto d = distances.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < count; ++i) {
        n(i) = results[static_cast<std::size_t>(i)].id;
        d(i) = results[static_cast<std::size_t>(i)].distance;
    }
    out["ids"] = ids;
    out["distances"] = distances;
}

static const char* kind_name(StepKind kind) {
    switch (kind) {
        case StepKind::EntryPoint:
            return "entry";
        case StepKind::GreedyHop:
            return "greedy_hop";
        case StepKind::Layer0Visit:
            return "layer0_visit";
        case StepKind::FallbackScan:
            return "fallback_scan";
    }
    return "unknown";
}

static py::dict hnsw_trace(const Bound<HnswIndex>& self, const FloatArray& query, std::size_t k,
                           std::size_t ef_search) {
    const HnswTrace trace = self.index.search_trace(single_query(query, self.dim), k, ef_search);
    py::list steps;
    for (const TraceStep& step : trace.steps) {
        py::dict item;
        item["layer"] = step.layer;
        item["from"] = step.from;
        item["to"] = step.to;
        item["distance"] = step.distance;
        item["kind"] = kind_name(step.kind);
        steps.append(item);
    }
    py::dict out;
    out["steps"] = steps;
    out["distance_evals"] = trace.distance_evals;
    out["used_fallback"] = trace.used_fallback;
    put_results(out, trace.results);
    return out;
}

static py::dict graph_snapshot(const Bound<HnswIndex>& self) {
    const HnswIndex& index = self.index;
    const auto count = static_cast<std::uint32_t>(index.size());
    py::list levels;
    for (std::uint32_t id = 0; id < count; ++id) {
        levels.append(index.node_level(id));
    }
    py::list layers;
    for (int level = 0; count > 0 && level <= index.max_level(); ++level) {
        py::list edges;
        for (std::uint32_t id = 0; id < count; ++id) {
            if (index.node_level(id) < level) {
                continue;
            }
            for (const std::uint32_t other : index.neighbors(id, level)) {
                edges.append(py::make_tuple(id, other));
            }
        }
        layers.append(edges);
    }
    py::dict out;
    out["entry_point"] = count > 0 ? static_cast<std::int64_t>(index.entry_point()) : -1;
    out["max_level"] = index.max_level();
    out["levels"] = levels;
    out["edges_by_layer"] = layers;
    return out;
}

static py::dict ivf_trace(const Bound<IvfFlatIndex>& self, const FloatArray& query, std::size_t k,
                          std::size_t nprobe) {
    const IvfTrace trace = self.index.search_trace(single_query(query, self.dim), k, nprobe);
    py::list cells;
    py::list distances;
    for (const Neighbor& cell : trace.probed_cells) {
        cells.append(cell.id);
        distances.append(cell.distance);
    }
    py::dict out;
    out["probed_cells"] = cells;
    out["centroid_distances"] = distances;
    out["scanned_ids"] = to_list(trace.scanned_ids);
    out["distance_evals"] = trace.distance_evals;
    put_results(out, trace.results);
    return out;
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
    hnsw.def("search_trace", &hnsw_trace, py::arg("query"), py::arg("k"), py::arg("ef_search"));
    hnsw.def("graph_snapshot", &graph_snapshot);
    ivf.def("search_trace", &ivf_trace, py::arg("query"), py::arg("k"), py::arg("nprobe"));
    ivf.def("centroids", [](const Bound<IvfFlatIndex>& self) {
        const auto& values = self.index.centroids_flat();
        const std::vector<py::ssize_t> shape{
            static_cast<py::ssize_t>(values.size() / self.dim),
            static_cast<py::ssize_t>(self.dim)};
        py::array_t<float> out(shape);
        std::copy(values.begin(), values.end(), out.mutable_data());
        return out;
    });
    ivf.def("list_ids", [](const Bound<IvfFlatIndex>& self) {
        py::list out;
        for (std::size_t c = 0; self.index.trained() && c < self.index.nlist(); ++c) {
            out.append(to_list(self.index.list_ids(c)));
        }
        return out;
    });
    auto pq = bind_common<IvfPqIndex>(module, "IvfPqIndex");
    pq.def(py::init([](std::size_t dim, std::size_t nlist, std::size_t m,
                       const std::string& metric) {
               return Bound<IvfPqIndex>{dim, IvfPqIndex(dim, parse_metric(metric), nlist, m)};
           }),
           py::arg("dim"), py::arg("nlist"), py::arg("m"), py::arg("metric") = "l2");
    pq.def("train", &train<IvfPqIndex>, py::arg("vectors"));
    bind_tunable(pq, "nprobe");
}