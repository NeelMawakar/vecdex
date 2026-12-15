#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "vecdex/flat_index.hpp"

using vecdex::FlatIndex;
using vecdex::Metric;
using Catch::Approx;

namespace {
std::vector<float> v(std::initializer_list<float> x) { return x; }
}  // namespace

TEST_CASE("distance values are correct by hand") {
  float a[] = {1, 2, 3}, b[] = {4, 6, 3};
  REQUIRE(vecdex::distance(Metric::L2, a, b, 3) == Approx(25.0f));          // 9+16+0
  REQUIRE(vecdex::distance(Metric::InnerProduct, a, b, 3) == Approx(1 - 25.0f));  // 4+12+9
  float x[] = {1, 0}, y[] = {0, 1}, z[] = {-2, 0}, zero[] = {0, 0};
  REQUIRE(vecdex::distance(Metric::Cosine, x, x, 2) == Approx(0.0f).margin(1e-6));
  REQUIRE(vecdex::distance(Metric::Cosine, x, y, 2) == Approx(1.0f));
  REQUIRE(vecdex::distance(Metric::Cosine, x, z, 2) == Approx(2.0f));
  REQUIRE(vecdex::distance(Metric::Cosine, x, zero, 2) == 1.0f);  // defined, not NaN
}

TEST_CASE("cosine ignores scale, L2 does not") {
  float a[] = {1, 2}, b[] = {10, 20};
  REQUIRE(vecdex::distance(Metric::Cosine, a, b, 2) == Approx(0.0f).margin(1e-6));
  REQUIRE(vecdex::distance(Metric::L2, a, b, 2) > 100.0f);
}

TEST_CASE("search returns nearest first") {
  FlatIndex idx(2, Metric::L2);
  idx.add(10, v({0, 0}));
  idx.add(11, v({3, 0}));
  idx.add(12, v({1, 0}));
  auto r = idx.search(v({0.9f, 0}), 2);
  REQUIRE(r.size() == 2);
  REQUIRE(r[0].id == 12);
  REQUIRE(r[1].id == 10);
  REQUIRE(r[0].distance < r[1].distance);
}

TEST_CASE("inner product prefers the larger dot product") {
  FlatIndex idx(2, Metric::InnerProduct);
  idx.add(1, v({1, 0}));
  idx.add(2, v({5, 0}));
  auto r = idx.search(v({1, 0}), 1);
  REQUIRE(r[0].id == 2);
}

TEST_CASE("cosine picks by angle") {
  FlatIndex idx(2, Metric::Cosine);
  idx.add(1, v({100, 1}));
  idx.add(2, v({1, 1}));
  REQUIRE(idx.search(v({1, 0.01f}), 1)[0].id == 1);
}

TEST_CASE("k edge cases") {
  FlatIndex idx(1, Metric::L2);
  REQUIRE(idx.search(v({0}), 5).empty());  // empty index
  idx.add(1, v({1}));
  idx.add(2, v({2}));
  REQUIRE(idx.search(v({0}), 0).empty());
  REQUIRE(idx.search(v({0}), 10).size() == 2);  // k > size
}

TEST_CASE("ties are broken by smaller id") {
  FlatIndex idx(1, Metric::L2);
  idx.add(7, v({1}));
  idx.add(3, v({-1}));
  idx.add(5, v({1}));
  auto r = idx.search(v({0}), 2);
  REQUIRE(r[0].id == 3);
  REQUIRE(r[1].id == 5);
}

TEST_CASE("invalid input is rejected") {
  REQUIRE_THROWS_AS(FlatIndex(0, Metric::L2), std::invalid_argument);
  FlatIndex idx(2, Metric::L2);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  REQUIRE_THROWS_AS(idx.add(1, v({1})), std::invalid_argument);
  REQUIRE_THROWS_AS(idx.add(1, v({nan, 0})), std::invalid_argument);
  REQUIRE_THROWS_AS(idx.add(1, v({0, inf})), std::invalid_argument);
  REQUIRE(idx.size() == 0);  // failed adds leave no trace
  idx.add(1, v({0, 0}));
  REQUIRE_THROWS_AS(idx.add(1, v({1, 1})), std::invalid_argument);  // duplicate
  REQUIRE(idx.size() == 1);
  REQUIRE_THROWS_AS(idx.search(v({1}), 1), std::invalid_argument);
  REQUIRE_THROWS_AS(idx.search(v({nan, 0}), 1), std::invalid_argument);
}

TEST_CASE("matches a full sort on random data, for every metric") {
  std::mt19937 rng(42);
  std::normal_distribution<float> g;
  const std::size_t dim = 13, n = 300, k = 17;
  for (Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
    FlatIndex idx(dim, m);
    std::vector<std::vector<float>> pts(n, std::vector<float>(dim));
    for (std::size_t i = 0; i < n; ++i) {
      for (auto& x : pts[i]) x = g(rng);
      idx.add(1000 + i, pts[i]);
    }
    std::vector<float> q(dim);
    for (auto& x : q) x = g(rng);

    std::vector<vecdex::Neighbor> all;
    for (std::size_t i = 0; i < n; ++i)
      all.push_back({1000 + i, vecdex::distance(m, q.data(), pts[i].data(), dim)});
    std::sort(all.begin(), all.end(), [](auto& a, auto& b) {
      return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
    });

    auto r = idx.search(q, k);
    REQUIRE(r.size() == k);
    for (std::size_t i = 0; i < k; ++i) {
      REQUIRE(r[i].id == all[i].id);
      REQUIRE(r[i].distance == Approx(all[i].distance).margin(1e-4));
    }
  }
}

TEST_CASE("values that could overflow squared sums are rejected") {
  FlatIndex idx(2, Metric::Cosine);
  REQUIRE_THROWS_AS(idx.add(1, v({1e20f, 1e20f})), std::invalid_argument);
  REQUIRE_THROWS_AS(idx.search(v({1e16f, 0}), 1), std::invalid_argument);
  // The largest accepted magnitude still gives finite, correct cosine distances.
  idx.add(1, v({1e15f, 1e15f}));
  idx.add(2, v({1e15f, -1e15f}));
  auto r = idx.search(v({1, 0.5f}), 2);
  REQUIRE(r[0].id == 1);
  REQUIRE(std::isfinite(r[0].distance));
  REQUIRE(r[0].distance == Approx(1 - 1.5 / (std::sqrt(2.0) * std::sqrt(1.25))).margin(1e-4));
}

TEST_CASE("a rejected add leaves the id reusable") {
  FlatIndex idx(2, Metric::L2);
  REQUIRE_THROWS_AS(idx.add(9, v({1e20f, 0})), std::invalid_argument);
  idx.add(9, v({1, 1}));
  REQUIRE(idx.size() == 1);
}
