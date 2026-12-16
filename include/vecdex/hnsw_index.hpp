#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <unordered_map>
#include <vector>

#include "vecdex/flat_index.hpp"  // Neighbor
#include "vecdex/metric.hpp"
#include "vecdex/storage.hpp"
#include <string>

namespace vecdex {

struct HnswParams {
  std::size_t m = 16;                  // max links per node on upper layers (layer 0 allows 2*m)
  std::size_t ef_construction = 200;   // candidate list size while inserting
  std::uint64_t seed = 42;             // level assignment is deterministic given the seed
};

// Approximate nearest-neighbour search on a Hierarchical Navigable Small World graph.
// Y. A. Malkov and D. A. Yashunin, "Efficient and robust approximate nearest neighbor
// search using Hierarchical Navigable Small World graphs", IEEE TPAMI 42(4), 2020
// (arXiv:1603.09320). Insert is Algorithm 1 (one entry point, the nearest, is passed down between layers, as in hnswlib, rather than the whole result set), layer search Algorithm 2, neighbour
// selection Algorithm 4 (the heuristic, with keepPrunedConnections).
//
// A moved-from index may only be destroyed or assigned to, and an index must not be moved
// while other threads use it.
//
// Thread safety: any number of threads may call search() and the accessors while one or more
// threads call add() or save(). Writers are serialised by one mutex. An add() does all of its
// searching (the expensive part) without blocking readers, because only writers change the
// graph, and takes the exclusive lock only to publish the new node and its link updates.
// The result of a search that overlaps an add() is as if it ran entirely before or entirely
// after that add().
class HnswIndex {
 public:
  // Throws std::invalid_argument if dim == 0, m < 2 or ef_construction < m.
  HnswIndex(std::size_t dim, Metric metric, HnswParams params = {});

  std::size_t dim() const noexcept { return dim_; }
  std::size_t size() const;           // live vectors (deleted ones are not counted)
  std::size_t deleted_count() const;  // deleted entries still in the graph
  Metric metric() const noexcept { return metric_; }
  const HnswParams& params() const noexcept { return params_; }
  int max_level() const;  // -1 when empty

  // Same validation and exceptions as FlatIndex::add.
  void add(std::uint64_t id, std::span<const float> vec);

  // Marks `id` deleted (a tombstone). Returns false if it is not present. A deleted vector
  // is never returned again and its id can be added again, but it stays in the graph, still
  // used to route searches (unlinking it would leave holes), and keeps its memory until
  // compacted(). Searching gets slower and recall can drop as tombstones pile up.
  bool remove(std::uint64_t id);

  // A new index holding only the live vectors, built by inserting them again in their
  // original order with the same parameters. The cost is a full build. Throws as add().
  HnswIndex compacted() const;

  // Up to k approximate nearest vectors, nearest first (ties by smaller id).
  // `ef` is the search breadth; it is raised to k if smaller. Larger ef gives
  // higher recall and lower speed. Throws on bad query as FlatIndex::search.
  //
  // With a `filter`, only vectors whose id it accepts are returned. Vectors it rejects are
  // still walked through, so the graph stays connected, but do not count towards `ef`: the
  // search keeps going until it has `ef` accepted candidates or has run out of graph. That
  // gets slow when few vectors pass, so if a sample suggests fewer than a quarter do, the
  // accepted vectors are scanned exactly instead (then `ef` is irrelevant and the result is
  // exact). See docs/DECISIONS.md for measurements.
  std::vector<Neighbor> search(std::span<const float> query, std::size_t k, std::size_t ef = 50,
                               const IdFilter& filter = {}) const;

  // Writes the index (vectors, graph and random state) to `path`, atomically. Throws IoError.
  void save(const std::string& path) const;
  // Memory-maps `path`; vectors are read in place, the graph is copied into memory. Checks
  // both checksums and the graph's structure (ids unique, links in range and within the
  // degree bounds, entry point on the top level) so that a corrupt file throws FormatError
  // instead of yielding an index that reads out of bounds. Adding to a loaded index
  // continues exactly as if it had never been saved.
  static HnswIndex load(const std::string& path);
  bool is_mapped() const;

  // Mean and max out-degree on layer 0, for tests and tuning.
  double mean_degree0() const;
  std::size_t max_degree0() const;
  std::size_t max_degree(int level) const;  // over nodes present on that level

 private:
  using Node = std::uint32_t;  // internal index into ids_/data_
  static constexpr Node kNoNode = 0xFFFFFFFFu;
  struct Cand {
    float dist;
    Node node;
  };

  const float* vec(Node n) const noexcept { return data_.data() + std::size_t{n} * dim_; }
  float dist(const float* q, Node n) const noexcept;
  float dist_nodes(Node a, Node b, Node pending, const float* pending_vec) const noexcept;
  Node greedy(const float* q, Node entry, int level) const;
  // Algorithm 2: returns up to ef nearest found, sorted nearest first.
  // With `accept` set, nodes it rejects are expanded but never returned or counted in ef.
  std::vector<Cand> search_layer(const float* q, Node entry, std::size_t ef, int level,
                                 std::vector<std::uint32_t>& visited, std::uint32_t& epoch,
                                 const std::function<bool(Node)>* accept = nullptr) const;
  // Algorithm 4: pick at most `m` diverse neighbours from candidates sorted nearest first.
  std::vector<Node> select_neighbors(const std::vector<Cand>& sorted, std::size_t m,
                                     Node pending = kNoNode, const float* pending_vec = nullptr) const;
  bool prefer_scan(const IdFilter& filter) const;
  std::vector<Neighbor> scan(std::span<const float> query, std::size_t k, const IdFilter& filter) const;
  std::size_t max_links(int level) const noexcept { return level == 0 ? 2 * params_.m : params_.m; }

  std::unique_ptr<Sync> sync_ = std::make_unique<Sync>();
  std::size_t dim_;
  Metric metric_;
  HnswParams params_;
  double level_mult_;
  std::mt19937_64 rng_;
  std::vector<std::uint64_t> ids_;
  std::unordered_map<std::uint64_t, Node> id_to_node_;  // live ids only
  std::vector<std::uint8_t> deleted_;                   // parallel to ids_
  std::size_t n_deleted_ = 0;
  VectorStore data_;
  // links_[node][level] = neighbours of node on that level (levels 0..level of node).
  std::vector<std::vector<std::vector<Node>>> links_;
  // Build-time visited stamps: one buffer reused by every insert instead of an O(n) allocation.
  std::vector<std::uint32_t> visited_;
  std::uint32_t epoch_ = 0;
  Node entry_ = 0;
  int max_level_ = -1;
};

}  // namespace vecdex
