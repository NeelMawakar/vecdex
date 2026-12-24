#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_set>
#include <vector>

#include "vecdex/flat_index.hpp"  // Neighbor, IdFilter
#include "vecdex/metric.hpp"

namespace vecdex {

// Product quantization (Jegou, Douze, Schmid, "Product quantization for nearest neighbor
// search", IEEE TPAMI 2011). A vector is cut into `m` equal pieces; each piece is replaced
// by the index (one byte) of the nearest of 256 centroids learned for that piece by
// k-means. A dim-float vector (4*dim bytes) becomes m bytes.
class ProductQuantizer {
 public:
  static constexpr std::size_t kCentroids = 256;

  // Throws std::invalid_argument unless dim > 0, m > 0 and dim % m == 0.
  ProductQuantizer(std::size_t dim, std::size_t m, std::uint64_t seed = 1);

  std::size_t dim() const noexcept { return dim_; }
  std::size_t m() const noexcept { return m_; }
  bool trained() const noexcept { return !centroids_.empty(); }

  // Learns the codebooks from `data` (row-major, n * dim floats) with k-means++ seeding and
  // `iterations` Lloyd steps per piece. Deterministic for a given seed on one standard library (std::uniform_real_distribution is not
  // specified bit for bit across implementations). Throws
  // std::invalid_argument if n < 256 (fewer points than centroids), the size is wrong, or a
  // value is not finite.
  void train(std::span<const float> data, std::size_t iterations = 20);

  // Writes m bytes. Throws std::logic_error if untrained, std::invalid_argument on a wrong length.
  void encode(std::span<const float> vec, std::uint8_t* code) const;
  // Writes dim floats: the centroids the code points to.
  void decode(const std::uint8_t* code, float* out) const;

  // Asymmetric distance computation: the query stays exact and only the stored side is
  // quantized. table(query, false)[j * 256 + c] is the squared L2 distance between piece j of
  // the query and centroid c of piece j; with dot = true it is their dot product. The
  // approximate distance to a code is then the sum of m table entries.
  std::vector<float> table(std::span<const float> query, bool dot) const;

 private:
  std::size_t dim_, m_, dsub_;
  std::uint64_t seed_;
  std::vector<float> centroids_;  // m * 256 * dsub
};

// Exhaustive search over product-quantized vectors. Memory per vector is m bytes plus an id
// (against 4*dim bytes for FlatIndex); distances are approximate because the stored
// vectors are rounded to centroids (the query is not). No exact re-ranking: the original
// vectors are not kept. Not thread safe; no persistence.
class PqIndex {
 public:
  PqIndex(std::size_t dim, Metric metric, std::size_t m, std::uint64_t seed = 1);

  // Throws std::logic_error if the index already holds vectors (their codes would be stale).
  void train(std::span<const float> data, std::size_t iterations = 20);
  bool trained() const noexcept { return pq_.trained(); }
  std::size_t size() const noexcept { return ids_.size(); }
  // Bytes used per stored vector (code + id).
  std::size_t bytes_per_vector() const noexcept { return pq_.m() + sizeof(std::uint64_t); }

  // Throws std::logic_error if untrained; std::invalid_argument on wrong length, non-finite
  // value or duplicate id.
  void add(std::uint64_t id, std::span<const float> vec);
  std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                               const IdFilter& filter = {}) const;

 private:
  std::vector<float> prepare(std::span<const float> v) const;  // validates; normalizes for cosine
  std::size_t dim_;
  Metric metric_;
  ProductQuantizer pq_;
  std::vector<std::uint64_t> ids_;
  std::unordered_set<std::uint64_t> seen_;
  std::vector<std::uint8_t> codes_;  // size() * m
};

}  // namespace vecdex
