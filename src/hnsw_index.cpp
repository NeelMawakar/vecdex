#include "vecdex/hnsw_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>

#include "vecdex/kernels.hpp"

namespace vecdex {
namespace {

constexpr float kMaxAbs = 1e15f;  // same bound as FlatIndex, see flat_index.cpp

void check_values(std::span<const float> v, const char* what) {
  for (float x : v)
    if (!(std::abs(x) <= kMaxAbs))
      throw std::invalid_argument(std::string(what) + " has a NaN, infinity or |value| > 1e15");
}

// Ties on distance are broken by node index so that runs are reproducible.
struct NearerFirst {  // for a min-heap via priority_queue
  template <class C> bool operator()(const C& a, const C& b) const {
    return a.dist != b.dist ? a.dist > b.dist : a.node > b.node;
  }
};
struct FartherFirst {  // max-heap: top is the worst
  template <class C> bool operator()(const C& a, const C& b) const {
    return a.dist != b.dist ? a.dist < b.dist : a.node < b.node;
  }
};

}  // namespace

HnswIndex::HnswIndex(std::size_t dim, Metric metric, HnswParams params)
    : dim_(dim), metric_(metric), params_(params), rng_(params.seed) {
  if (dim == 0) throw std::invalid_argument("dim must be positive");
  if (params.m < 2) throw std::invalid_argument("m must be at least 2");
  if (params.ef_construction < params.m)
    throw std::invalid_argument("ef_construction must be at least m");
  level_mult_ = 1.0 / std::log(static_cast<double>(params.m));
}

float HnswIndex::dist(const float* q, Node n) const noexcept {
  return distance(best_kernels(), metric_, q, vec(n), dim_);
}

HnswIndex::Node HnswIndex::greedy(const float* q, Node entry, int level) const {
  Node cur = entry;
  float best = dist(q, cur);
  for (bool moved = true; moved;) {
    moved = false;
    for (Node nb : links_[cur][static_cast<std::size_t>(level)]) {
      float d = dist(q, nb);
      if (d < best) {
        best = d;
        cur = nb;
        moved = true;
      }
    }
  }
  return cur;
}

std::vector<HnswIndex::Cand> HnswIndex::search_layer(const float* q, Node entry, std::size_t ef,
                                                     int level) const {
  std::vector<char> seen(ids_.size(), 0);
  std::priority_queue<Cand, std::vector<Cand>, NearerFirst> candidates;  // nearest on top
  std::priority_queue<Cand, std::vector<Cand>, FartherFirst> found;      // farthest on top
  Cand e{dist(q, entry), entry};
  seen[entry] = 1;
  candidates.push(e);
  found.push(e);
  while (!candidates.empty()) {
    Cand c = candidates.top();
    if (found.size() >= ef && c.dist > found.top().dist) break;  // nothing closer can follow
    candidates.pop();
    for (Node nb : links_[c.node][static_cast<std::size_t>(level)]) {
      if (seen[nb]) continue;
      seen[nb] = 1;
      float d = dist(q, nb);
      if (found.size() < ef || d < found.top().dist) {
        candidates.push({d, nb});
        found.push({d, nb});
        if (found.size() > ef) found.pop();
      }
    }
  }
  std::vector<Cand> out(found.size());
  for (std::size_t i = out.size(); i-- > 0;) {
    out[i] = found.top();
    found.pop();
  }
  return out;
}

std::vector<HnswIndex::Node> HnswIndex::select_neighbors(const std::vector<Cand>& sorted,
                                                         std::size_t m) const {
  // Keep a candidate only if it is nearer to the base point than to every neighbour
  // already kept. This spreads links over directions instead of clustering them.
  std::vector<Node> kept, pruned;
  for (const Cand& c : sorted) {
    if (kept.size() >= m) break;
    bool good = true;
    for (Node k : kept)
      if (dist(vec(c.node), k) < c.dist) {
        good = false;
        break;
      }
    (good ? kept : pruned).push_back(c.node);
  }
  // keepPrunedConnections (paper, Algorithm 4): top up with the nearest rejected
  // candidates so nodes with tightly clustered neighbours keep m links.
  for (std::size_t i = 0; i < pruned.size() && kept.size() < m; ++i) kept.push_back(pruned[i]);
  return kept;
}

void HnswIndex::add(std::uint64_t id, std::span<const float> v) {
  if (v.size() != dim_) throw std::invalid_argument("vector has wrong dimension");
  check_values(v, "vector");
  if (id_to_node_.count(id) != 0) throw std::invalid_argument("duplicate id");
  if (ids_.size() >= std::numeric_limits<Node>::max())
    throw std::length_error("too many vectors");

  // Level ~ floor(-ln(U) * mL), U in (0,1]. Drawn before any state changes except rng_.
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  const int level = static_cast<int>(std::floor(-std::log(1.0 - uni(rng_)) * level_mult_));

  const Node n = static_cast<Node>(ids_.size());
  data_.insert(data_.end(), v.begin(), v.end());
  ids_.push_back(id);
  links_.emplace_back(static_cast<std::size_t>(level) + 1);
  id_to_node_.emplace(id, n);
  if (max_level_ < 0) {
    entry_ = n;
    max_level_ = level;
    return;
  }

  const float* q = vec(n);
  Node ep = entry_;
  for (int l = max_level_; l > level; --l) ep = greedy(q, ep, l);
  for (int l = std::min(level, max_level_); l >= 0; --l) {
    auto cands = search_layer(q, ep, params_.ef_construction, l);
    ep = cands.front().node;
    auto chosen = select_neighbors(cands, params_.m);
    links_[n][static_cast<std::size_t>(l)] = chosen;
    for (Node nb : chosen) {
      auto& list = links_[nb][static_cast<std::size_t>(l)];
      list.push_back(n);
      if (list.size() > max_links(l)) {
        // Re-select this neighbour's links with the same heuristic.
        std::vector<Cand> cs;
        cs.reserve(list.size());
        for (Node x : list) cs.push_back({dist(vec(nb), x), x});
        std::sort(cs.begin(), cs.end(), [](const Cand& a, const Cand& b) {
          return a.dist != b.dist ? a.dist < b.dist : a.node < b.node;
        });
        list = select_neighbors(cs, max_links(l));
      }
    }
  }
  if (level > max_level_) {
    max_level_ = level;
    entry_ = n;
  }
}

std::vector<Neighbor> HnswIndex::search(std::span<const float> query, std::size_t k,
                                        std::size_t ef) const {
  if (query.size() != dim_) throw std::invalid_argument("query has wrong dimension");
  check_values(query, "query");
  if (k == 0 || ids_.empty()) return {};
  Node ep = entry_;
  for (int l = max_level_; l > 0; --l) ep = greedy(query.data(), ep, l);
  auto found = search_layer(query.data(), ep, std::max(ef, k), 0);
  std::vector<Neighbor> out;
  for (const Cand& c : found) out.push_back({ids_[c.node], c.dist});
  std::sort(out.begin(), out.end(), [](const Neighbor& a, const Neighbor& b) {
    return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
  });
  if (out.size() > k) out.resize(k);
  return out;
}

double HnswIndex::mean_degree0() const {
  if (ids_.empty()) return 0;
  std::size_t t = 0;
  for (const auto& l : links_) t += l[0].size();
  return static_cast<double>(t) / static_cast<double>(ids_.size());
}

std::size_t HnswIndex::max_degree0() const {
  std::size_t m = 0;
  for (const auto& l : links_) m = std::max(m, l[0].size());
  return m;
}

}  // namespace vecdex
