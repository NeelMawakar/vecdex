#include "vecdex/hnsw_index.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <sstream>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>

#include "vecdex/kernels.hpp"
#include "persist.hpp"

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
  if (params.m < 2 || params.m > 1024) throw std::invalid_argument("m must be in [2, 1024]");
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
                                                     int level, std::vector<std::uint32_t>& seen,
                                                     std::uint32_t& epoch,
                                                     const std::function<bool(Node)>* accept) const {
  // seen[x] == epoch means visited in this call; bumping epoch clears all in O(1).
  if (seen.size() < ids_.size()) seen.resize(ids_.size(), 0);
  if (++epoch == 0) { std::fill(seen.begin(), seen.end(), 0); epoch = 1; }
  std::priority_queue<Cand, std::vector<Cand>, NearerFirst> candidates;  // nearest on top
  std::priority_queue<Cand, std::vector<Cand>, FartherFirst> found;      // farthest on top
  Cand e{dist(q, entry), entry};
  seen[entry] = epoch;
  candidates.push(e);
  if (!accept || (*accept)(entry)) found.push(e);
  while (!candidates.empty()) {
    Cand c = candidates.top();
    if (found.size() >= ef && c.dist > found.top().dist) break;  // nothing closer can follow
    candidates.pop();
    for (Node nb : links_[c.node][static_cast<std::size_t>(level)]) {
      if (seen[nb] == epoch) continue;
      seen[nb] = epoch;
      float d = dist(q, nb);
      if (found.size() < ef || d < found.top().dist) {
        candidates.push({d, nb});
        if (!accept || (*accept)(nb)) {
          found.push({d, nb});
          if (found.size() > ef) found.pop();
        }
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

float HnswIndex::dist_nodes(Node a, Node b, Node pending, const float* pv) const noexcept {
  // `pending` is a node being inserted whose vector is not stored yet.
  return distance(best_kernels(), metric_, a == pending ? pv : vec(a), b == pending ? pv : vec(b), dim_);
}

std::vector<HnswIndex::Node> HnswIndex::select_neighbors(const std::vector<Cand>& sorted,
                                                         std::size_t m, Node pending,
                                                         const float* pending_vec) const {
  // Keep a candidate only if it is nearer to the base point than to every neighbour
  // already kept. This spreads links over directions instead of clustering them.
  std::vector<Node> kept, pruned;
  for (const Cand& c : sorted) {
    if (kept.size() >= m) break;
    bool good = true;
    for (Node k : kept)
      if (dist_nodes(c.node, k, pending, pending_vec) < c.dist) {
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

std::size_t HnswIndex::size() const {
  std::shared_lock lock(sync_->rw);
  return ids_.size() - n_deleted_;
}
std::size_t HnswIndex::deleted_count() const {
  std::shared_lock lock(sync_->rw);
  return n_deleted_;
}

bool HnswIndex::remove(std::uint64_t id) {
  std::lock_guard writer(sync_->writer);
  std::unique_lock lock(sync_->rw);
  auto it = id_to_node_.find(id);
  if (it == id_to_node_.end()) return false;
  deleted_[it->second] = 1;
  ++n_deleted_;
  id_to_node_.erase(it);
  return true;
}

HnswIndex HnswIndex::compacted() const {
  std::lock_guard writer(sync_->writer);  // no concurrent add/remove; searches may continue
  HnswIndex out(dim_, metric_, params_);
  for (std::size_t i = 0; i < ids_.size(); ++i)
    if (!deleted_[i]) out.add(ids_[i], {vec(static_cast<Node>(i)), dim_});
  return out;
}
int HnswIndex::max_level() const {
  std::shared_lock lock(sync_->rw);
  return max_level_;
}
bool HnswIndex::is_mapped() const {
  std::shared_lock lock(sync_->rw);
  return data_.is_mapped();
}

void HnswIndex::add(std::uint64_t id, std::span<const float> v) {
  // One writer at a time. While holding this, nothing else can change the graph, so the
  // reads below need no lock; searches proceed in parallel until the commit step.
  std::lock_guard writer(sync_->writer);
  if (v.size() != dim_) throw std::invalid_argument("vector has wrong dimension");
  check_values(v, "vector");
  if (id_to_node_.count(id) != 0) throw std::invalid_argument("duplicate id");
  if (ids_.size() >= std::numeric_limits<Node>::max())
    throw std::length_error("too many vectors");

  // Strong exception guarantee: phases 1 and 2 only read the index and build the new links
  // in local variables; phase 3 commits. If anything throws before the commit, the index
  // (and the random sequence) is unchanged.
  const auto rng_before = rng_;
  try {
    // Level ~ floor(-ln(U) * mL), U in (0,1].
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int level = static_cast<int>(std::floor(-std::log(1.0 - uni(rng_)) * level_mult_));
    const Node n = static_cast<Node>(ids_.size());
    const float* q = v.data();

    struct Update { Node node; int level; std::vector<Node> links; };
    std::vector<std::vector<Node>> new_links(static_cast<std::size_t>(level) + 1);
    std::vector<Update> updates;

    if (max_level_ >= 0) {
      Node ep = entry_;
      for (int l = max_level_; l > level; --l) ep = greedy(q, ep, l);
      for (int l = std::min(level, max_level_); l >= 0; --l) {
        auto cands = search_layer(q, ep, params_.ef_construction, l, visited_, epoch_);
        ep = cands.front().node;
        auto chosen = select_neighbors(cands, params_.m);
        for (Node nb : chosen) {
          std::vector<Node> list = links_[nb][static_cast<std::size_t>(l)];
          list.push_back(n);
          if (list.size() > max_links(l)) {
            // Re-select this neighbour's links with the same heuristic (the new node is
            // not stored yet, so its vector comes from the argument).
            std::vector<Cand> cs;
            cs.reserve(list.size());
            for (Node x : list) cs.push_back({dist_nodes(nb, x, n, q), x});
            std::sort(cs.begin(), cs.end(), [](const Cand& a, const Cand& b) {
              return a.dist != b.dist ? a.dist < b.dist : a.node < b.node;
            });
            list = select_neighbors(cs, max_links(l), n, q);
          }
          updates.push_back({nb, l, std::move(list)});
        }
        new_links[static_cast<std::size_t>(l)] = std::move(chosen);
      }
    }

    // Phase 3: the only steps that can still throw are these appends, undone on failure.
    // Searches are excluded from here to the end of the block.
    std::unique_lock publish(sync_->rw);
    const std::size_t old_data = data_.size();
    data_.append(v);
    try {
      ids_.push_back(id);
      try {
        links_.push_back(std::move(new_links));
        try {
          deleted_.push_back(0);
          try {
            id_to_node_.emplace(id, n);
          } catch (...) { deleted_.pop_back(); throw; }
        } catch (...) { links_.pop_back(); throw; }
      } catch (...) { ids_.pop_back(); throw; }
    } catch (...) { data_.resize(old_data); throw; }

    for (auto& u : updates) links_[u.node][static_cast<std::size_t>(u.level)] = std::move(u.links);
    if (max_level_ < 0 || level > max_level_) {
      max_level_ = level;
      entry_ = n;
    }
  } catch (...) {
    rng_ = rng_before;
    throw;
  }
}

// Walking the graph with a selective filter costs about ef / (fraction accepted) distance
// computations, while an exact scan costs one per accepted vector plus one filter call per
// vector. Measured crossover (docs/DECISIONS.md) is near a quarter, so estimate the fraction
// from an evenly spaced sample of live nodes and scan below that. A wrong estimate only
// costs speed: both paths return correct results. Caller holds the shared lock.
bool HnswIndex::prefer_scan(const IdFilter& filter) const {
  constexpr std::size_t kSample = 256;
  const std::size_t n = ids_.size();
  // An odd step, so a filter like "id % 4 == 0" over ids in insertion order does not line up with it.
  const std::size_t step = std::max<std::size_t>(1, n / kSample) | 1;
  std::size_t seen = 0, accepted = 0;
  for (std::size_t i = 0; i < n; i += step) {
    if (deleted_[i]) continue;
    ++seen;
    accepted += filter(ids_[i]) ? 1 : 0;
  }
  return accepted * 4 < seen;
}

std::vector<Neighbor> HnswIndex::scan(std::span<const float> query, std::size_t k,
                                      const IdFilter& filter) const {
  std::vector<Neighbor> out;
  for (std::size_t i = 0; i < ids_.size(); ++i) {
    if (deleted_[i] || !filter(ids_[i])) continue;
    out.push_back({ids_[i], dist(query.data(), static_cast<Node>(i))});
  }
  auto closer = [](const Neighbor& a, const Neighbor& b) {
    return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
  };
  if (out.size() > k) {
    std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(), closer);
    out.resize(k);
  } else {
    std::sort(out.begin(), out.end(), closer);
  }
  return out;
}

std::vector<Neighbor> HnswIndex::search(std::span<const float> query, std::size_t k,
                                        std::size_t ef, const IdFilter& filter) const {
  if (query.size() != dim_) throw std::invalid_argument("query has wrong dimension");
  check_values(query, "query");
  std::shared_lock lock(sync_->rw);
  if (k == 0 || ids_.size() == n_deleted_) return {};
  Node ep = entry_;
  for (int l = max_level_; l > 0; --l) ep = greedy(query.data(), ep, l);
  if (filter && prefer_scan(filter)) return scan(query, k, filter);
  std::vector<std::uint32_t> seen;
  std::uint32_t epoch = 0;
  std::function<bool(Node)> accept;
  if (n_deleted_ != 0 || filter)
    accept = [&](Node n) { return !deleted_[n] && (!filter || filter(ids_[n])); };
  auto found = search_layer(query.data(), ep, std::max(ef, k), 0, seen, epoch,
                            accept ? &accept : nullptr);
  std::vector<Neighbor> out;
  for (const Cand& c : found) out.push_back({ids_[c.node], c.dist});
  std::sort(out.begin(), out.end(), [](const Neighbor& a, const Neighbor& b) {
    return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
  });
  if (out.size() > k) out.resize(k);
  return out;
}

double HnswIndex::mean_degree0() const {
  std::shared_lock lock(sync_->rw);
  if (ids_.empty()) return 0;
  std::size_t t = 0;
  for (const auto& l : links_) t += l[0].size();
  return static_cast<double>(t) / static_cast<double>(ids_.size());
}

std::size_t HnswIndex::max_degree0() const {
  std::shared_lock lock(sync_->rw);
  std::size_t m = 0;
  for (const auto& l : links_) m = std::max(m, l[0].size());
  return m;
}

std::size_t HnswIndex::max_degree(int level) const {
  std::shared_lock lock(sync_->rw);
  std::size_t m = 0;
  for (const auto& l : links_)
    if (static_cast<std::size_t>(level) < l.size()) m = std::max(m, l[static_cast<std::size_t>(level)].size());
  return m;
}

void HnswIndex::save(const std::string& path) const {
  std::lock_guard writer(sync_->writer);  // rng_ is writer state; this also stops adds
  std::shared_lock lock(sync_->rw);
  persist::Header h;
  h.kind = persist::kHnsw;
  h.metric = static_cast<std::uint32_t>(metric_);
  h.dim = static_cast<std::uint32_t>(dim_);
  h.count = ids_.size();
  h.m = static_cast<std::uint32_t>(params_.m);
  h.ef_construction = static_cast<std::uint32_t>(params_.ef_construction);
  h.seed = params_.seed;
  h.max_level = max_level_;
  h.entry = entry_;
  // Per node: number of levels, then for each level its degree and neighbours.
  std::vector<unsigned char> links;
  for (const auto& node : links_) {
    persist::put_u32(links, static_cast<std::uint32_t>(node.size()));
    for (const auto& lvl : node) {
      persist::put_u32(links, static_cast<std::uint32_t>(lvl.size()));
      for (Node nb : lvl) persist::put_u32(links, nb);
    }
  }
  std::ostringstream rng;
  rng << rng_;  // text form of the standard engine state (312 words and a position)
  std::vector<unsigned char> bitmap;  // one bit per node, only if something is deleted
  if (n_deleted_ != 0) {
    bitmap.assign((ids_.size() + 7) / 8, 0);
    for (std::size_t i = 0; i < ids_.size(); ++i)
      if (deleted_[i]) bitmap[i / 8] = static_cast<unsigned char>(bitmap[i / 8] | (1u << (i % 8)));
  }
  persist::write_file(path, h, ids_.data(), data_.data(), links, rng.str(), bitmap);
}

HnswIndex HnswIndex::load(const std::string& path) {
  auto file = std::make_shared<const MappedFile>(path.c_str());
  const persist::Header h = persist::parse_and_verify(*file);
  if (h.kind != persist::kHnsw) throw FormatError("file holds a different kind of index (expected hnsw)");
  std::unique_ptr<HnswIndex> up;
  try {
    up = std::make_unique<HnswIndex>(h.dim, static_cast<Metric>(h.metric),
                                     HnswParams{h.m, h.ef_construction, h.seed});
  } catch (const std::invalid_argument& e) {
    throw FormatError(std::string("bad parameters in file: ") + e.what());
  }
  HnswIndex& idx = *up;
  const auto n = static_cast<std::size_t>(h.count);
  if (n >= std::numeric_limits<Node>::max()) throw FormatError("too many vectors");

  idx.ids_.resize(n);
  if (n > 0) std::memcpy(idx.ids_.data(), file->data() + h.ids_off, n * 8);
  idx.deleted_.assign(n, 0);
  if (h.del_len != 0) {
    const unsigned char* bits = file->data() + h.del_off;
    for (std::size_t i = 0; i < n; ++i)
      if ((bits[i / 8] >> (i % 8)) & 1u) {
        idx.deleted_[i] = 1;
        ++idx.n_deleted_;
      }
    if (n % 8 != 0 && (bits[n / 8] >> (n % 8)) != 0) throw FormatError("padding bits of the deleted section are set");
  }
  idx.id_to_node_.reserve(n);
  for (std::size_t i = 0; i < n; ++i)  // a deleted id may have been added again, so only live ids must be unique
    if (!idx.deleted_[i] && !idx.id_to_node_.emplace(idx.ids_[i], static_cast<Node>(i)).second)
      throw FormatError("duplicate id in file");
  const float* v = reinterpret_cast<const float*>(file->data() + h.vec_off);  // 64-byte aligned
  for (std::size_t i = 0; i < n * h.dim; ++i)
    if (!(std::abs(v[i]) <= kMaxAbs)) throw FormatError("stored vector has a NaN, infinity or huge value");

  // Graph. A neighbour list can be at most as long as the section, so reserve nothing from
  // untrusted counts; every count is checked against the bytes that remain.
  persist::Cursor cur{file->data() + h.links_off, file->data() + h.links_off + h.links_len};
  idx.links_.resize(n);
  int top = -1;
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint32_t levels = cur.u32();
    if (levels == 0 || levels > 64) throw FormatError("bad level count");
    top = std::max(top, static_cast<int>(levels) - 1);
    idx.links_[i].resize(levels);
    for (std::uint32_t l = 0; l < levels; ++l) {
      const std::uint32_t deg = cur.u32();
      if (deg > idx.max_links(static_cast<int>(l))) throw FormatError("node degree exceeds the bound");
      if (static_cast<std::uint64_t>(cur.end - cur.p) < std::uint64_t{deg} * 4)
        throw FormatError("links section is truncated");
      auto& list = idx.links_[i][l];
      list.resize(deg);
      for (auto& nb : list) {
        nb = cur.u32();
        if (nb >= n || nb == i) throw FormatError("link out of range or to itself");
      }
    }
  }
  if (cur.p != cur.end) throw FormatError("links section has trailing bytes");
  // A link on level l must point at a node that exists on level l.
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t l = 0; l < idx.links_[i].size(); ++l)
      for (Node nb : idx.links_[i][l])
        if (idx.links_[nb].size() <= l) throw FormatError("link to a node absent from that level");
  if (n == 0) {
    if (h.max_level != -1) throw FormatError("empty index with a top level");
  } else {
    if (h.max_level != top) throw FormatError("top level does not match the graph");
    if (h.entry >= n || static_cast<int>(idx.links_[h.entry].size()) - 1 != top)
      throw FormatError("entry point is not on the top level");
  }
  idx.max_level_ = h.max_level;
  idx.entry_ = n == 0 ? 0 : h.entry;

  // Random state: accept only the layout this standard library writes (312 words, then a
  // position no larger than 312), because a corrupt position makes the engine read out of
  // bounds.
  const std::string text(reinterpret_cast<const char*>(file->data() + h.rng_off), h.rng_len);
  {
    std::istringstream words(text);
    std::uint64_t x = 0, last = 0;
    std::size_t count = 0;
    while (words >> x) {
      last = x;
      ++count;
    }
    if (!words.eof() || count != 313 || last > 312)
      throw FormatError("random state is not understood");
  }
  std::istringstream is(text);
  is >> idx.rng_;
  if (!is) throw FormatError("random state is not understood");

  idx.data_ = VectorStore(file, v, n * h.dim);
  return std::move(idx);
}

}  // namespace vecdex
