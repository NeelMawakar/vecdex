#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
#include <vector>

#include "vecdex/flat_index.hpp"
#include "vecdex/pq.hpp"

using namespace vecdex;

namespace {

// n points around `clusters` random centres.
std::vector<float> clustered(std::size_t n, std::size_t dim, std::size_t clusters, float spread,
                             unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0, 1);
  std::vector<float> centres(clusters * dim);
  for (float& c : centres) c = g(rng);
  std::vector<float> out(n * dim);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t d = 0; d < dim; ++d)
      out[i * dim + d] = centres[(i % clusters) * dim + d] + spread * g(rng);
  return out;
}

float sq(const float* a, const float* b, std::size_t n) {
  float s = 0;
  for (std::size_t i = 0; i < n; ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
  return s;
}

}  // namespace

TEST_CASE("pq: constructor and training validate their input") {
  CHECK_THROWS_AS(ProductQuantizer(0, 1), std::invalid_argument);
  CHECK_THROWS_AS(ProductQuantizer(8, 0), std::invalid_argument);
  CHECK_THROWS_AS(ProductQuantizer(10, 4), std::invalid_argument);  // 4 does not divide 10
  ProductQuantizer pq(8, 2);
  std::vector<float> v(8, 0.5f), code(2);
  std::uint8_t c[2];
  CHECK_THROWS_AS(pq.encode(v, c), std::logic_error);  // untrained
  CHECK_THROWS_AS(pq.table(v, false), std::logic_error);
  CHECK_THROWS_AS(pq.train(clustered(255, 8, 4, 0.1f, 1)), std::invalid_argument);  // < 256 points
  auto bad = clustered(300, 8, 4, 0.1f, 1);
  bad[17] = std::nanf("");
  CHECK_THROWS_AS(pq.train(bad), std::invalid_argument);
  bad.pop_back();
  CHECK_THROWS_AS(pq.train(bad), std::invalid_argument);  // not a multiple of dim
  CHECK(!pq.trained());
}

TEST_CASE("pq: few distinct points are reproduced almost exactly") {
  // 16 clusters per piece fit easily in 256 centroids, so the error must be tiny.
  const std::size_t dim = 8;
  auto data = clustered(2000, dim, 16, 0.01f, 3);
  ProductQuantizer pq(dim, 4, 7);
  pq.train(data);
  double err = 0;
  std::vector<float> rec(dim);
  std::uint8_t code[4];
  for (std::size_t i = 0; i < 2000; ++i) {
    pq.encode({&data[i * dim], dim}, code);
    pq.decode(code, rec.data());
    err += sq(&data[i * dim], rec.data(), dim);
  }
  CHECK(err / 2000 < 1e-3);  // data variance per vector is about 8 (unit-variance centres)
}

TEST_CASE("pq: training is deterministic for a seed and copes with identical points") {
  auto data = clustered(600, 12, 40, 0.3f, 5);
  ProductQuantizer a(12, 3, 11), b(12, 3, 11);
  a.train(data);
  b.train(data);
  std::uint8_t ca[3], cb[3];
  for (std::size_t i = 0; i < 600; i += 37) {
    a.encode({&data[i * 12], 12}, ca);
    b.encode({&data[i * 12], 12}, cb);
    CHECK(std::equal(ca, ca + 3, cb));
  }
  // All points identical: every k-means++ draw has zero weight; empty clusters everywhere.
  std::vector<float> same(300 * 12, 0.25f);
  ProductQuantizer c(12, 3);
  c.train(same);
  std::vector<float> v(12, 0.25f), rec(12);
  c.encode(v, ca);
  c.decode(ca, rec.data());
  CHECK(sq(v.data(), rec.data(), 12) < 1e-10f);
}

TEST_CASE("pq: table sums equal the distance to the decoded vector") {
  const std::size_t dim = 16;
  auto data = clustered(1000, dim, 50, 0.5f, 9);
  ProductQuantizer pq(dim, 4);
  pq.train(data);
  auto q = clustered(5, dim, 5, 1.0f, 99);
  std::vector<float> rec(dim);
  for (std::size_t qi = 0; qi < 5; ++qi) {
    auto tl2 = pq.table({&q[qi * dim], dim}, false);
    auto tdot = pq.table({&q[qi * dim], dim}, true);
    for (std::size_t i = 0; i < 1000; i += 97) {
      std::uint8_t code[4];
      pq.encode({&data[i * dim], dim}, code);
      pq.decode(code, rec.data());
      float s = 0, dt = 0, dd = 0;
      for (std::size_t j = 0; j < 4; ++j) { s += tl2[j * 256 + code[j]]; dt += tdot[j * 256 + code[j]]; }
      for (std::size_t d = 0; d < dim; ++d) dd += q[qi * dim + d] * rec[d];
      CHECK(std::fabs(s - sq(&q[qi * dim], rec.data(), dim)) < 1e-3f);
      CHECK(std::fabs(dt - dd) < 1e-3f);
    }
  }
}

TEST_CASE("pq index: recall against exact search, and the codes are small") {
  const std::size_t dim = 32, n = 5000;
  auto data = clustered(n, dim, 50, 0.4f, 21);
  for (Metric metric : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
    PqIndex pq(dim, metric, 8, 3);
    FlatIndex flat(dim, metric);
    pq.train(data);
    for (std::size_t i = 0; i < n; ++i) {
      pq.add(i, {&data[i * dim], dim});
      flat.add(i, {&data[i * dim], dim});
    }
    CHECK(pq.bytes_per_vector() == 16);
    auto qs = clustered(50, dim, 50, 0.4f, 77);
    double hit = 0;
    for (std::size_t qi = 0; qi < 50; ++qi) {
      std::span<const float> q{&qs[qi * dim], dim};
      auto truth = flat.search(q, 10), got = pq.search(q, 10);
      REQUIRE(got.size() == 10);
      for (std::size_t i = 1; i < got.size(); ++i) CHECK(got[i - 1].distance <= got[i].distance);
      for (auto& g : got) for (auto& t : truth) if (g.id == t.id) { hit += 1; break; }
    }
    // A deliberately low bar (random guessing would give 10/5000 = 0.002); the measured
    // recall-memory trade-off is in docs/DECISIONS.md.
    CHECK(hit / 500 > 0.3);
  }
}

TEST_CASE("pq index: filters, limits and errors") {
  const std::size_t dim = 8;
  auto data = clustered(400, dim, 20, 0.2f, 4);
  PqIndex idx(dim, Metric::L2, 2);
  std::vector<float> v(dim, 0.0f);
  CHECK_THROWS_AS(idx.add(1, v), std::logic_error);
  CHECK_THROWS_AS(idx.search(v, 1), std::logic_error);
  idx.train(data);
  for (std::size_t i = 0; i < 400; ++i) idx.add(i * 2, {&data[i * dim], dim});
  CHECK(idx.size() == 400);
  CHECK_THROWS_AS(idx.add(0, v), std::invalid_argument);  // duplicate
  CHECK(idx.size() == 400);
  CHECK_THROWS_AS(idx.add(1001, std::span<const float>(v).first(3)), std::invalid_argument);
  v[2] = INFINITY;
  CHECK_THROWS_AS(idx.add(1001, v), std::invalid_argument);
  CHECK_THROWS_AS(idx.search(v, 1), std::invalid_argument);
  CHECK(idx.size() == 400);
  std::span<const float> q{&data[0], dim};
  CHECK(idx.search(q, 0).empty());
  CHECK(idx.search(q, 1000).size() == 400);
  auto odd = idx.search(q, 5, [](std::uint64_t id) { return id % 4 == 0; });
  REQUIRE(odd.size() == 5);
  for (auto& h : odd) CHECK(h.id % 4 == 0);
  CHECK(idx.search(q, 5, [](std::uint64_t) { return false; }).empty());
  CHECK(idx.search(q, 1)[0].id % 2 == 0);
}

TEST_CASE("pq index: cosine ignores length, zero vector is at about distance 1") {
  const std::size_t dim = 8;
  auto data = clustered(300, dim, 10, 0.2f, 6);
  PqIndex idx(dim, Metric::Cosine, 2);
  idx.train(data);
  std::vector<float> a(data.begin(), data.begin() + dim), scaled(dim), zero(dim, 0.0f);
  for (std::size_t d = 0; d < dim; ++d) scaled[d] = a[d] * 100;
  idx.add(1, a);
  idx.add(2, zero);
  auto r1 = idx.search(a, 2), r2 = idx.search(scaled, 2);
  REQUIRE(r1.size() == 2);
  CHECK(r1[0].id == 1);
  CHECK(r2[0].id == 1);
  CHECK(std::fabs(r1[0].distance - r2[0].distance) < 1e-5f);
  // The zero vector is rounded to the nearest centroids, so its distance is only about 1.
  CHECK(std::fabs(r1[1].distance - 1.0f) < 0.2f);
}

TEST_CASE("pq index: retraining a populated index is refused; ties come back by id; dim == m") {
  const std::size_t dim = 4;
  auto data = clustered(300, dim, 10, 0.2f, 8);
  PqIndex idx(dim, Metric::L2, 4);  // m == dim: one float per piece
  idx.train(data);
  std::vector<float> v(data.begin(), data.begin() + dim);
  idx.add(9, v);
  idx.add(3, v);
  idx.add(5, v);
  CHECK_THROWS_AS(idx.train(data), std::logic_error);
  auto r = idx.search(v, 3);
  REQUIRE(r.size() == 3);
  CHECK(r[0].id == 3);
  CHECK(r[1].id == 5);
  CHECK(r[2].id == 9);
  std::vector<float> big(dim, 2e15f);
  CHECK_THROWS_AS(idx.add(1, big), std::invalid_argument);
  CHECK_THROWS_AS(idx.search(std::span<const float>(v).first(2), 1), std::invalid_argument);
  CHECK(idx.search(std::vector<float>(dim, 0.0f), 1).size() == 1);  // a zero query is fine
}

TEST_CASE("pq: exactly 256 training points are accepted and reproduced") {
  ProductQuantizer pq(2, 1);
  std::vector<float> d(256 * 2);
  for (std::size_t i = 0; i < 256; ++i) { d[2 * i] = float(i); d[2 * i + 1] = float(i % 7); }
  pq.train(d);
  std::uint8_t c;
  std::vector<float> rec(2);
  for (std::size_t i = 0; i < 256; i += 5) {
    pq.encode({&d[2 * i], 2}, &c);
    pq.decode(&c, rec.data());
    CHECK(sq(&d[2 * i], rec.data(), 2) < 1e-6f);
  }
  CHECK_THROWS_AS(pq.table(std::vector<float>(3), false), std::invalid_argument);
}
