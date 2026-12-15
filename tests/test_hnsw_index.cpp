#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <vector>

#include "vecdex/flat_index.hpp"
#include "vecdex/hnsw_index.hpp"

using vecdex::FlatIndex;
using vecdex::HnswIndex;
using vecdex::HnswParams;
using vecdex::Metric;
using Catch::Approx;

namespace {

// Gaussian-mixture data: 20 clusters, so there is real neighbourhood structure.
std::vector<std::vector<float>> make_data(std::size_t n, std::size_t dim, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.f, 1.f);
  std::vector<std::vector<float>> centers(20, std::vector<float>(dim));
  for (auto& c : centers) for (auto& x : c) x = 4.f * g(rng);
  std::vector<std::vector<float>> out(n, std::vector<float>(dim));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t d = 0; d < dim; ++d) out[i][d] = centers[i % 20][d] + g(rng);
  return out;
}

double recall(Metric m, std::size_t n, std::size_t dim, std::size_t k, std::size_t ef,
              HnswParams p = {}) {
  auto data = make_data(n, dim, 1);
  auto queries = make_data(100, dim, 2);
  FlatIndex flat(dim, m);
  HnswIndex hnsw(dim, m, p);
  for (std::size_t i = 0; i < n; ++i) { flat.add(i, data[i]); hnsw.add(i, data[i]); }
  std::size_t hit = 0, total = 0;
  for (auto& q : queries) {
    auto truth = flat.search(q, k);
    auto got = hnsw.search(q, k, ef);
    std::set<std::uint64_t> t;
    for (auto& r : truth) t.insert(r.id);
    for (auto& r : got) hit += t.count(r.id);
    total += truth.size();
  }
  return static_cast<double>(hit) / static_cast<double>(total);
}

}  // namespace

TEST_CASE("hnsw recall against the flat index, every metric") {
  for (Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
    INFO("metric " << static_cast<int>(m));
    // Inner product is not a metric, so graph search is weaker there; the bar is lower.
    double bar = (m == Metric::InnerProduct) ? 0.85 : 0.95;
    REQUIRE(recall(m, 2000, 24, 10, 100) >= bar);
  }
}

TEST_CASE("larger ef never lowers recall much, and ef = n is exact") {
  double lo = recall(Metric::L2, 1500, 16, 10, 10);
  double hi = recall(Metric::L2, 1500, 16, 10, 200);
  REQUIRE(hi >= lo);
  REQUIRE(recall(Metric::L2, 300, 8, 10, 300) == 1.0);  // ef >= n visits the whole connected graph
}

TEST_CASE("results are sorted, unique, and distances match the metric") {
  auto data = make_data(500, 8, 3);
  HnswIndex idx(8, Metric::L2);
  for (std::size_t i = 0; i < data.size(); ++i) idx.add(1000 + i, data[i]);
  auto r = idx.search(data[7], 20, 64);
  REQUIRE(r.size() == 20);
  REQUIRE(r[0].id == 1007);
  REQUIRE(r[0].distance == 0.f);
  std::set<std::uint64_t> ids;
  for (std::size_t i = 0; i < r.size(); ++i) {
    ids.insert(r[i].id);
    if (i) REQUIRE(r[i - 1].distance <= r[i].distance);
    REQUIRE(r[i].distance == Approx(vecdex::distance(Metric::L2, data[7].data(),
                                                     data[r[i].id - 1000].data(), 8)).epsilon(1e-5));
  }
  REQUIRE(ids.size() == r.size());
}

TEST_CASE("degree bounds hold: layer 0 at most 2m") {
  HnswParams p; p.m = 8; p.ef_construction = 50;
  auto data = make_data(1500, 12, 4);
  HnswIndex idx(12, Metric::L2, p);
  for (std::size_t i = 0; i < data.size(); ++i) idx.add(i, data[i]);
  REQUIRE(idx.max_degree0() <= 16);
  for (int l = 1; l <= idx.max_level(); ++l) REQUIRE(idx.max_degree(l) <= 8);  // upper layers: m
  REQUIRE(idx.mean_degree0() > 6.0);  // well connected: most nodes keep several links
  REQUIRE(idx.max_level() >= 1);      // 1500 points at m=8 virtually always give an upper layer
}

TEST_CASE("same seed and insertion order give identical results; seeds differ in structure") {
  auto data = make_data(400, 8, 5);
  HnswParams p1, p2; p2.seed = 7;
  HnswIndex a(8, Metric::L2, p1), b(8, Metric::L2, p1), c(8, Metric::L2, p2);
  for (std::size_t i = 0; i < data.size(); ++i) { a.add(i, data[i]); b.add(i, data[i]); c.add(i, data[i]); }
  auto q = make_data(1, 8, 9)[0];
  auto ra = a.search(q, 10), rb = b.search(q, 10);
  REQUIRE(ra.size() == rb.size());
  for (std::size_t i = 0; i < ra.size(); ++i) REQUIRE(ra[i].id == rb[i].id);
  REQUIRE(a.mean_degree0() == b.mean_degree0());
  REQUIRE(a.max_level() == b.max_level());
  // Another seed builds another graph: a shallow search (ef = k = 3) answers differently somewhere.
  std::size_t differing = 0;
  for (auto& qq : make_data(100, 8, 11)) {
    auto x = a.search(qq, 3, 3), y = c.search(qq, 3, 3);
    for (std::size_t i = 0; i < x.size(); ++i) differing += x[i].id != y[i].id;
  }
  REQUIRE(differing > 0);
}

TEST_CASE("small and degenerate cases") {
  HnswIndex idx(2, Metric::L2);
  REQUIRE(idx.search(std::vector<float>{0, 0}, 5).empty());
  REQUIRE(idx.max_level() == -1);
  idx.add(5, std::vector<float>{1, 1});
  auto r = idx.search(std::vector<float>{0, 0}, 5);
  REQUIRE(r.size() == 1);
  REQUIRE(r[0].id == 5);
  REQUIRE(idx.search(std::vector<float>{0, 0}, 0).empty());
  idx.add(6, std::vector<float>{1, 1});  // identical vectors, different ids
  r = idx.search(std::vector<float>{1, 1}, 5);
  REQUIRE(r.size() == 2);
  REQUIRE(r[0].id == 5);  // tie broken by smaller id
  REQUIRE(r[1].id == 6);
}

TEST_CASE("many identical vectors do not crash and give well-formed results") {
  HnswIndex idx(4, Metric::Cosine);
  for (std::uint64_t i = 0; i < 300; ++i) idx.add(i, std::vector<float>{1, 2, 3, 4});
  idx.add(1000, std::vector<float>{-4, 3, -2, 1});
  REQUIRE(idx.size() == 301);
  auto r = idx.search(std::vector<float>{1, 2, 3, 4}, 10, 50);
  REQUIRE(r.size() == 10);
  for (auto& n : r) { REQUIRE(n.id < 300); REQUIRE(n.distance < 1e-6f); }
  // Known limitation, see docs/DECISIONS.md: with hundreds of exact duplicates the
  // graph fragments (this index reaches only a fraction of them), so we assert
  // nothing about completeness here.
}

TEST_CASE("input validation matches the flat index") {
  HnswIndex idx(3, Metric::L2);
  REQUIRE_THROWS_AS(HnswIndex(0, Metric::L2), std::invalid_argument);
  HnswParams bad; bad.m = 1;
  REQUIRE_THROWS_AS(HnswIndex(3, Metric::L2, bad), std::invalid_argument);
  bad = {}; bad.m = 5000;
  REQUIRE_THROWS_AS(HnswIndex(3, Metric::L2, bad), std::invalid_argument);
  bad = {}; bad.ef_construction = 4;
  REQUIRE_THROWS_AS(HnswIndex(3, Metric::L2, bad), std::invalid_argument);
  REQUIRE_THROWS_AS(idx.add(1, std::vector<float>{1, 2}), std::invalid_argument);
  REQUIRE_THROWS_AS(idx.add(1, std::vector<float>{1, 2, std::nanf("")}), std::invalid_argument);
  REQUIRE_THROWS_AS(idx.add(1, std::vector<float>{1, 2, 1e20f}), std::invalid_argument);
  idx.add(1, std::vector<float>{1, 2, 3});
  REQUIRE_THROWS_AS(idx.add(1, std::vector<float>{3, 2, 1}), std::invalid_argument);
  REQUIRE(idx.size() == 1);  // failed adds leave the index unchanged
  REQUIRE_THROWS_AS(idx.search(std::vector<float>{1, 2}, 1), std::invalid_argument);
  REQUIRE_THROWS_AS(idx.search(std::vector<float>{1, 2, std::numeric_limits<float>::infinity()}, 1),
                    std::invalid_argument);
}
