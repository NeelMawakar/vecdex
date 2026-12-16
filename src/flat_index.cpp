#include "vecdex/flat_index.hpp"

#include "vecdex/kernels.hpp"
#include "persist.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace vecdex {
namespace {

// Squares and sums of components must not overflow float, or cosine and L2
// would produce inf/NaN and break the heap ordering. With |x| <= 1e15 a
// squared sum stays below 1e30 * dim, far under the float maximum (3.4e38).
constexpr float kMaxAbs = 1e15f;

void check_values(std::span<const float> v, const char* what) {
  for (float x : v)
    if (!(std::abs(x) <= kMaxAbs))  // also false for NaN
      throw std::invalid_argument(std::string(what) + " has a NaN, infinity or |value| > 1e15");
}

// Orders closer results first, so a max-heap keeps the k best.
bool closer(const Neighbor& a, const Neighbor& b) {
  if (a.distance != b.distance) return a.distance < b.distance;
  return a.id < b.id;
}

}  // namespace

FlatIndex::FlatIndex(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
  if (dim == 0) throw std::invalid_argument("dim must be positive");
}

void FlatIndex::add(std::uint64_t id, std::span<const float> vec) {
  if (vec.size() != dim_) throw std::invalid_argument("vector has wrong dimension");
  check_values(vec, "vector");
  std::lock_guard writer(sync_->writer);  // queue here, not at the reader gate
  std::unique_lock lock(sync_->rw);
  if (slot_.count(id) != 0) throw std::invalid_argument("duplicate id");
  const std::size_t old = data_.size();
  data_.append(vec);
  try {
    ids_.push_back(id);
    try {
      slot_.emplace(id, ids_.size() - 1);
    } catch (...) {
      ids_.pop_back();
      throw;
    }
  } catch (...) {
    data_.resize(old);
    throw;
  }
}

bool FlatIndex::remove(std::uint64_t id) {
  std::lock_guard writer(sync_->writer);
  std::unique_lock lock(sync_->rw);
  auto it = slot_.find(id);
  if (it == slot_.end()) return false;
  const std::size_t at = it->second, last = ids_.size() - 1;
  if (at != last) {
    // Copy the last vector over the removed one first: it is the only step that can throw
    // (copying a mapped store into memory), so a failure leaves the index unchanged.
    data_.materialize();  // before taking a pointer into the store: this invalidates data()
    data_.overwrite(at * dim_, {data_.data() + last * dim_, dim_});
    ids_[at] = ids_[last];
    slot_[ids_[at]] = at;
  }
  data_.resize(last * dim_);
  ids_.pop_back();
  slot_.erase(id);
  return true;
}

std::vector<Neighbor> FlatIndex::search(std::span<const float> query, std::size_t k,
                                        const IdFilter& filter) const {
  if (query.size() != dim_) throw std::invalid_argument("query has wrong dimension");
  check_values(query, "query");
  std::shared_lock lock(sync_->rw);
  if (k == 0 || ids_.empty()) return {};

  const Kernels& kernels = best_kernels();
  // Max-heap of the k best so far: the top is the worst of them.
  std::priority_queue<Neighbor, std::vector<Neighbor>, decltype(&closer)> heap(&closer);
  for (std::size_t i = 0; i < ids_.size(); ++i) {
    if (filter && !filter(ids_[i])) continue;
    Neighbor n{ids_[i], distance(kernels, metric_, query.data(), data_.data() + i * dim_, dim_)};
    if (heap.size() < k) {
      heap.push(n);
    } else if (closer(n, heap.top())) {
      heap.pop();
      heap.push(n);
    }
  }
  std::vector<Neighbor> out(heap.size());
  for (std::size_t i = out.size(); i-- > 0;) {
    out[i] = heap.top();
    heap.pop();
  }
  return out;
}

std::size_t FlatIndex::size() const {
  std::shared_lock lock(sync_->rw);
  return ids_.size();
}
bool FlatIndex::is_mapped() const {
  std::shared_lock lock(sync_->rw);
  return data_.is_mapped();
}

void FlatIndex::save(const std::string& path) const {
  std::lock_guard writer(sync_->writer);  // adds wait here, so queued adds never hold up searches
  std::shared_lock lock(sync_->rw);
  persist::Header h;
  h.kind = persist::kFlat;
  h.metric = static_cast<std::uint32_t>(metric_);
  h.dim = static_cast<std::uint32_t>(dim_);
  h.count = ids_.size();
  persist::write_file(path, h, ids_.data(), data_.data(), {}, {});
}

FlatIndex FlatIndex::load(const std::string& path) {
  auto file = std::make_shared<const MappedFile>(path.c_str());
  const persist::Header h = persist::parse_and_verify(*file);
  if (h.kind != persist::kFlat) throw FormatError("file holds a different kind of index (expected flat)");
  if (h.links_len != 0 || h.rng_len != 0) throw FormatError("flat index file has extra sections");
  FlatIndex idx(h.dim, static_cast<Metric>(h.metric));
  const auto n = static_cast<std::size_t>(h.count);
  idx.ids_.resize(n);
  if (n > 0) std::memcpy(idx.ids_.data(), file->data() + h.ids_off, n * 8);
  idx.slot_.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    if (!idx.slot_.emplace(idx.ids_[i], i).second) throw FormatError("duplicate id in file");
  const float* v = reinterpret_cast<const float*>(file->data() + h.vec_off);  // 64-byte aligned
  for (std::size_t i = 0; i < n * h.dim; ++i)
    if (!(std::abs(v[i]) <= kMaxAbs)) throw FormatError("stored vector has a NaN, infinity or huge value");
  idx.data_ = VectorStore(file, v, n * h.dim);
  return idx;
}

}  // namespace vecdex
