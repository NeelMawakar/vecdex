// Python bindings (nanobind). Arrays are read in place when they are C-contiguous
// float32 (ids: uint64); anything else is converted by nanobind, which copies.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "vecdex/flat_index.hpp"
#include "vecdex/hnsw_index.hpp"
#include "vecdex/kernels.hpp"
#include "vecdex/parallel.hpp"
#include "vecdex/storage.hpp"
#include "vecdex/version.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Vecs = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Ids = nb::ndarray<const std::uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using IdsOut = nb::ndarray<nb::numpy, std::uint64_t, nb::ndim<2>>;
using DistOut = nb::ndarray<nb::numpy, float, nb::ndim<2>>;

constexpr std::uint64_t kNoId = std::numeric_limits<std::uint64_t>::max();

vecdex::Metric parse_metric(const std::string& s) {
  if (s == "l2") return vecdex::Metric::L2;
  if (s == "ip") return vecdex::Metric::InnerProduct;
  if (s == "cosine") return vecdex::Metric::Cosine;
  throw std::invalid_argument("metric must be 'l2', 'ip' or 'cosine'");
}

void check_shape(const Vecs& v, std::size_t dim) {
  if (v.shape(1) != dim) throw std::invalid_argument("array has wrong number of columns");
}

template <class Index>
void add_many(Index& idx, Ids ids, Vecs vecs) {
  check_shape(vecs, idx.dim());
  if (ids.shape(0) != vecs.shape(0)) throw std::invalid_argument("ids and vectors differ in length");
  // Not atomic: if row i is rejected (bad value, duplicate id), rows before i stay added.
  // The GIL is released: the arrays are kept alive by the caller's references, and the
  // index serialises writers itself.
  nb::gil_scoped_release release;
  for (std::size_t i = 0; i < vecs.shape(0); ++i)
    idx.add(ids.data()[i], {vecs.data() + i * idx.dim(), idx.dim()});
}

// Returns (ids, distances), each shape (n_queries, k). Missing results (index smaller
// than k) are padded with id 2**64-1 and distance +inf.
template <class Index, class... Extra>
nb::tuple search_many(const Index& idx, Vecs q, std::size_t k, std::size_t threads, Extra... extra) {
  check_shape(q, idx.dim());
  const std::size_t n = q.shape(0);
  auto* ids = new std::uint64_t[n * k];
  auto* dist = new float[n * k];
  nb::capsule own_ids(ids, [](void* p) noexcept { delete[] static_cast<std::uint64_t*>(p); });
  nb::capsule own_dist(dist, [](void* p) noexcept { delete[] static_cast<float*>(p); });
  for (std::size_t i = 0; i < n * k; ++i) { ids[i] = kNoId; dist[i] = std::numeric_limits<float>::infinity(); }
  {
    // Queries are independent and each writes only its own row, so they run in parallel
    // with the GIL released. An exception from any query is rethrown here.
    nb::gil_scoped_release release;
    vecdex::parallel_for(n, threads, [&](std::size_t i) {
      auto hits = idx.search({q.data() + i * idx.dim(), idx.dim()}, k, extra...);
      for (std::size_t j = 0; j < hits.size(); ++j) { ids[i * k + j] = hits[j].id; dist[i * k + j] = hits[j].distance; }
    });
  }
  return nb::make_tuple(IdsOut(ids, {n, k}, own_ids), DistOut(dist, {n, k}, own_dist));
}

}  // namespace

NB_MODULE(vecdex, m) {
  m.doc() = "vecdex: exact and HNSW vector search";
  m.attr("__version__") = std::string(vecdex::version());
  m.def("simd", [] { return std::string(vecdex::isa_name(vecdex::best_kernels().isa)); },
        "Name of the distance kernels in use on this CPU ('scalar' or 'avx2').");

  // FormatError (a damaged or unsupported file) is a ValueError; IoError is an OSError.
  nb::exception<vecdex::FormatError>(m, "FormatError", PyExc_ValueError);
  nb::exception<vecdex::IoError>(m, "IoError", PyExc_OSError);

  nb::class_<vecdex::FlatIndex>(m, "FlatIndex", "Exact search; ground truth for recall.")
      .def("__init__", [](vecdex::FlatIndex* self, std::size_t dim, const std::string& metric) {
             new (self) vecdex::FlatIndex(dim, parse_metric(metric));
           }, "dim"_a, "metric"_a = "l2")
      .def_prop_ro("dim", &vecdex::FlatIndex::dim)
      .def("__len__", &vecdex::FlatIndex::size)
      .def("add", &add_many<vecdex::FlatIndex>, "ids"_a, "vectors"_a)
      .def("search", [](const vecdex::FlatIndex& i, Vecs q, std::size_t k, std::size_t threads) {
             return search_many(i, q, k, threads);
           }, "queries"_a, "k"_a = 10, "threads"_a = 1)
      .def("save", &vecdex::FlatIndex::save, "path"_a, "Write the index to a file (atomically).")
      .def_static("load", &vecdex::FlatIndex::load, "path"_a,
                  "Memory-map a saved index. Raises vecdex.FormatError if the file is damaged.");

  nb::class_<vecdex::HnswIndex>(m, "HnswIndex", "Approximate search on an HNSW graph.")
      .def("__init__", [](vecdex::HnswIndex* self, std::size_t dim, const std::string& metric,
                          std::size_t m, std::size_t ef_construction, std::uint64_t seed) {
             new (self) vecdex::HnswIndex(dim, parse_metric(metric), {m, ef_construction, seed});
           }, "dim"_a, "metric"_a = "l2", "m"_a = 16, "ef_construction"_a = 200, "seed"_a = 42)
      .def_prop_ro("dim", &vecdex::HnswIndex::dim)
      .def("__len__", &vecdex::HnswIndex::size)
      .def("add", &add_many<vecdex::HnswIndex>, "ids"_a, "vectors"_a)
      .def("search", [](const vecdex::HnswIndex& i, Vecs q, std::size_t k, std::size_t ef, std::size_t threads) {
             return search_many(i, q, k, threads, ef);
           }, "queries"_a, "k"_a = 10, "ef"_a = 50, "threads"_a = 1)
      .def("save", &vecdex::HnswIndex::save, "path"_a, "Write the index to a file (atomically).")
      .def_static("load", &vecdex::HnswIndex::load, "path"_a,
                  "Memory-map a saved index. Raises vecdex.FormatError if the file is damaged.");
}
