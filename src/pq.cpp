#include "vecdex/pq.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>

namespace vecdex {
namespace {

constexpr std::size_t K = ProductQuantizer::kCentroids;

float l2(const float* a, const float* b, std::size_t n) {
  float s = 0;
  for (std::size_t i = 0; i < n; ++i) {
    float d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

std::size_t nearest(const float* c, const float* x, std::size_t dsub) {
  std::size_t best = 0;
  float bd = std::numeric_limits<float>::infinity();
  for (std::size_t j = 0; j < K; ++j) {
    float d = l2(c + j * dsub, x, dsub);
    if (d < bd) bd = d, best = j;
  }
  return best;
}

}  // namespace

ProductQuantizer::ProductQuantizer(std::size_t dim, std::size_t m, std::uint64_t seed)
    : dim_(dim), m_(m), dsub_(0), seed_(seed) {
  if (dim == 0 || m == 0 || dim % m != 0)
    throw std::invalid_argument("pq: dim and m must be positive and m must divide dim");
  dsub_ = dim / m;
}

void ProductQuantizer::train(std::span<const float> data, std::size_t iterations) {
  if (data.size() % dim_ != 0) throw std::invalid_argument("pq: training size is not a multiple of dim");
  const std::size_t n = data.size() / dim_;
  if (n < K) throw std::invalid_argument("pq: need at least 256 training vectors");
  for (float v : data)
    if (!std::isfinite(v)) throw std::invalid_argument("pq: non-finite training value");

  std::mt19937_64 rng(seed_);
  std::vector<float> cent(m_ * K * dsub_);
  std::vector<float> piece(n * dsub_);  // the training data restricted to one piece
  std::vector<float> mind(n);
  std::vector<std::uint32_t> assign(n);
  std::vector<double> sum(K * dsub_);
  std::vector<std::size_t> count(K);

  for (std::size_t j = 0; j < m_; ++j) {
    for (std::size_t i = 0; i < n; ++i)
      std::copy_n(&data[i * dim_ + j * dsub_], dsub_, &piece[i * dsub_]);
    float* c = &cent[j * K * dsub_];

    // k-means++ seeding (Arthur & Vassilvitskii, 2007): each new centre is drawn with
    // probability proportional to its squared distance from the nearest centre so far.
    std::copy_n(&piece[(rng() % n) * dsub_], dsub_, c);
    for (std::size_t i = 0; i < n; ++i) mind[i] = l2(&piece[i * dsub_], c, dsub_);
    for (std::size_t k = 1; k < K; ++k) {
      double total = 0;
      for (float d : mind) total += d;
      std::size_t pick = n - 1;
      if (total > 0) {
        double r = std::uniform_real_distribution<double>(0, total)(rng), acc = 0;
        for (std::size_t i = 0; i < n; ++i) {
          acc += mind[i];
          if (acc >= r && mind[i] > 0) { pick = i; break; }
        }
      } else {
        pick = rng() % n;  // all points already coincide with a centre
      }
      std::copy_n(&piece[pick * dsub_], dsub_, c + k * dsub_);
      for (std::size_t i = 0; i < n; ++i)
        mind[i] = std::min(mind[i], l2(&piece[i * dsub_], c + k * dsub_, dsub_));
    }

    // Lloyd iterations.
    for (std::size_t it = 0; it < iterations; ++it) {
      std::fill(sum.begin(), sum.end(), 0.0);
      std::fill(count.begin(), count.end(), 0);
      for (std::size_t i = 0; i < n; ++i) {
        std::size_t a = nearest(c, &piece[i * dsub_], dsub_);
        assign[i] = static_cast<std::uint32_t>(a);
        ++count[a];
        for (std::size_t d = 0; d < dsub_; ++d) sum[a * dsub_ + d] += piece[i * dsub_ + d];
      }
      bool moved = false;
      for (std::size_t k = 0; k < K; ++k) {
        if (count[k] == 0) {
          // An empty cluster would waste a code: restart it at a random training point.
          std::copy_n(&piece[(rng() % n) * dsub_], dsub_, c + k * dsub_);
          continue;  // not counted as movement, so identical data can stop early
        }
        for (std::size_t d = 0; d < dsub_; ++d) {
          float v = static_cast<float>(sum[k * dsub_ + d] / static_cast<double>(count[k]));
          if (v != c[k * dsub_ + d]) moved = true;
          c[k * dsub_ + d] = v;
        }
      }
      if (!moved) break;
    }
  }
  centroids_ = std::move(cent);
}

void ProductQuantizer::encode(std::span<const float> vec, std::uint8_t* code) const {
  if (!trained()) throw std::logic_error("pq: not trained");
  if (vec.size() != dim_) throw std::invalid_argument("pq: wrong vector length");
  for (std::size_t j = 0; j < m_; ++j)
    code[j] = static_cast<std::uint8_t>(nearest(&centroids_[j * K * dsub_], &vec[j * dsub_], dsub_));
}

void ProductQuantizer::decode(const std::uint8_t* code, float* out) const {
  if (!trained()) throw std::logic_error("pq: not trained");
  for (std::size_t j = 0; j < m_; ++j)
    std::copy_n(&centroids_[(j * K + code[j]) * dsub_], dsub_, out + j * dsub_);
}

std::vector<float> ProductQuantizer::table(std::span<const float> query, bool dot) const {
  if (!trained()) throw std::logic_error("pq: not trained");
  if (query.size() != dim_) throw std::invalid_argument("pq: wrong query length");
  std::vector<float> t(m_ * K);
  for (std::size_t j = 0; j < m_; ++j)
    for (std::size_t c = 0; c < K; ++c) {
      const float* cc = &centroids_[(j * K + c) * dsub_];
      const float* q = &query[j * dsub_];
      float s = 0;
      if (dot) for (std::size_t d = 0; d < dsub_; ++d) s += q[d] * cc[d];
      else s = l2(q, cc, dsub_);
      t[j * K + c] = s;
    }
  return t;
}

PqIndex::PqIndex(std::size_t dim, Metric metric, std::size_t m, std::uint64_t seed)
    : dim_(dim), metric_(metric), pq_(dim, m, seed) {}

std::vector<float> PqIndex::prepare(std::span<const float> v) const {
  if (v.size() != dim_) throw std::invalid_argument("pq index: wrong vector length");
  std::vector<float> out(v.begin(), v.end());
  double nn = 0;
  for (float x : out) {
    if (!std::isfinite(x) || std::fabs(x) > 1e15f) throw std::invalid_argument("pq index: value not finite or too large");
    nn += double(x) * x;
  }
  if (metric_ == Metric::Cosine && nn > 0) {
    float inv = static_cast<float>(1.0 / std::sqrt(nn));
    for (float& x : out) x *= inv;  // zero vectors stay zero: cosine distance 1, as in FlatIndex
  }
  return out;
}

void PqIndex::train(std::span<const float> data, std::size_t iterations) {
  if (!ids_.empty()) throw std::logic_error("pq index: cannot retrain an index that holds vectors");
  if (data.size() % dim_ != 0) throw std::invalid_argument("pq index: training size is not a multiple of dim");
  std::vector<float> prepared;
  prepared.reserve(data.size());
  for (std::size_t i = 0; i < data.size(); i += dim_) {
    auto p = prepare(data.subspan(i, dim_));
    prepared.insert(prepared.end(), p.begin(), p.end());
  }
  pq_.train(prepared, iterations);
}

void PqIndex::add(std::uint64_t id, std::span<const float> vec) {
  if (!trained()) throw std::logic_error("pq index: not trained");
  auto p = prepare(vec);
  if (seen_.count(id)) throw std::invalid_argument("pq index: duplicate id");
  std::vector<std::uint8_t> code(pq_.m());
  pq_.encode(p, code.data());
  // Reserve first so that the three appends below cannot fail halfway.
  ids_.reserve(ids_.size() + 1);
  codes_.reserve(codes_.size() + code.size());
  seen_.reserve(seen_.size() + 1);
  ids_.push_back(id);
  codes_.insert(codes_.end(), code.begin(), code.end());
  seen_.insert(id);
}

std::vector<Neighbor> PqIndex::search(std::span<const float> query, std::size_t k,
                                      const IdFilter& filter) const {
  if (!trained()) throw std::logic_error("pq index: not trained");
  auto q = prepare(query);
  const bool dot = metric_ != Metric::L2;
  auto t = pq_.table(q, dot);
  const std::size_t m = pq_.m();
  auto worse = [](const Neighbor& a, const Neighbor& b) {  // heap top = worst kept
    return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
  };
  std::priority_queue<Neighbor, std::vector<Neighbor>, decltype(worse)> heap(worse);
  for (std::size_t i = 0; i < ids_.size() && k > 0; ++i) {
    if (filter && !filter(ids_[i])) continue;
    const std::uint8_t* c = &codes_[i * m];
    float s = 0;
    for (std::size_t j = 0; j < m; ++j) s += t[j * K + c[j]];
    Neighbor nb{ids_[i], dot ? 1.0f - s : s};
    if (heap.size() < k) heap.push(nb);
    else if (worse(nb, heap.top())) { heap.pop(); heap.push(nb); }
  }
  std::vector<Neighbor> out(heap.size());
  for (std::size_t i = out.size(); i-- > 0;) { out[i] = heap.top(); heap.pop(); }
  return out;
}

}  // namespace vecdex
