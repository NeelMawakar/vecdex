#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <vector>

#include "vecdex/metric.hpp"
#include "vecdex/storage.hpp"
#include <string>

namespace vecdex {

// Decides, from an id, whether a vector may appear in the results of a filtered search.
// It is called from the searching thread (possibly many times per vector) and must not
// call back into the index.
using IdFilter = std::function<bool(std::uint64_t)>;

struct Neighbor {
  std::uint64_t id;
  float distance;
};

// A moved-from index may only be destroyed or assigned to, and an index must not be moved
// while other threads use it.
//
// Thread safety: any number of threads may call search() (and the accessors) while others
// call add() or save(). Writers are serialised with each other and block searches while
// they append.
//
// Exact nearest-neighbour search by scanning every vector. It is the ground
// truth for measuring the recall of approximate indexes.
class FlatIndex {
 public:
  // Throws std::invalid_argument if dim == 0.
  FlatIndex(std::size_t dim, Metric metric);

  std::size_t dim() const noexcept { return dim_; }
  std::size_t size() const;
  Metric metric() const noexcept { return metric_; }

  // Adds a vector under `id`. Throws std::invalid_argument on a wrong length,
  // a non-finite value, or a duplicate id.
  void add(std::uint64_t id, std::span<const float> vec);

  // Removes `id`. Returns false if it is not present. The vector is really deleted (the
  // last vector takes its place), so the id can be added again.
  bool remove(std::uint64_t id);

  // The k nearest vectors, nearest first. Ties on distance are broken by the
  // smaller id so results are deterministic. Returns min(k, size()) results.
  // Throws std::invalid_argument on a wrong length or a query with such values.
  // Cosine treats a vector whose squared norm underflows to 0 (all |x| < ~1e-19)
  // as a zero vector, at distance 1.
  // With a `filter`, only vectors whose id it accepts are considered, so the result is the
  // exact top k of the accepted set.
  std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                               const IdFilter& filter = {}) const;

  // Writes the index to `path` (atomically: a temporary file, then rename). Throws IoError.
  void save(const std::string& path) const;
  // Memory-maps `path` and returns the index; the vectors are read in place, not copied
  // (add() copies them on first use). Verifies both checksums and every structural
  // invariant first, so a corrupt file throws FormatError and never produces a bad index.
  static FlatIndex load(const std::string& path);
  bool is_mapped() const;

 private:
  std::size_t dim_;
  Metric metric_;
  std::vector<std::uint64_t> ids_;
  std::unordered_map<std::uint64_t, std::size_t> slot_;  // id -> position in ids_/data_
  std::unique_ptr<Sync> sync_ = std::make_unique<Sync>();
  VectorStore data_;  // row-major, size() * dim_
};

}  // namespace vecdex
