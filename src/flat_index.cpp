#include "vecdex/flat_index.hpp"

#include "vecdex/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_set>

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
  if (id_set_.count(id) != 0)
    throw std::invalid_argument("duplicate id");
  const std::size_t old = data_.size();
  data_.insert(data_.end(), vec.begin(), vec.end());
  try {
    ids_.push_back(id);
    try {
      id_set_.insert(id);
    } catch (...) {
      ids_.pop_back();
      throw;
    }
  } catch (...) {
    data_.resize(old);
    throw;
  }
}

std::vector<Neighbor> FlatIndex::search(std::span<const float> query, std::size_t k) const {
  if (query.size() != dim_) throw std::invalid_argument("query has wrong dimension");
  check_values(query, "query");
  if (k == 0 || ids_.empty()) return {};

  const Kernels& kernels = best_kernels();
  // Max-heap of the k best so far: the top is the worst of them.
  std::priority_queue<Neighbor, std::vector<Neighbor>, decltype(&closer)> heap(&closer);
  for (std::size_t i = 0; i < ids_.size(); ++i) {
    Neighbor n{ids_[i], distance(kernels, metric_, query.data(), &data_[i * dim_], dim_)};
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

}  // namespace vecdex
