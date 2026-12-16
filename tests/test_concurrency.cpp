// These tests are meant to be run under ThreadSanitizer (VECDEX_SANITIZE=thread), which
// reports any data race; in a plain build they check results.
#include <catch2/catch_test_macros.hpp>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>
#include <random>

#include "vecdex/flat_index.hpp"
#include "vecdex/hnsw_index.hpp"
#include "vecdex/parallel.hpp"

using namespace vecdex;

namespace {

constexpr std::size_t kDim = 12;

std::vector<std::vector<float>> make_vectors(std::size_t n, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> d;
  std::vector<std::vector<float>> v(n, std::vector<float>(kDim));
  for (auto& r : v) for (auto& x : r) x = d(g);
  return v;
}

bool well_formed(const std::vector<Neighbor>& r, std::size_t k, std::uint64_t id_limit) {
  if (r.size() > k) return false;
  std::set<std::uint64_t> seen;
  for (std::size_t i = 0; i < r.size(); ++i) {
    if (r[i].id >= id_limit || !seen.insert(r[i].id).second) return false;
    if (!std::isfinite(r[i].distance)) return false;
    if (i > 0 && r[i].distance < r[i - 1].distance) return false;
  }
  return true;
}

// Runs `readers` threads that search in a loop until `stop`, while `writer` runs on this thread.
template <class Index, class Writer>
std::size_t with_readers(Index& idx, int readers, std::uint64_t id_limit, Writer&& writer, bool& ok) {
  std::atomic<bool> stop{false}, bad{false};
  std::atomic<std::size_t> searches{0};
  auto queries = make_vectors(64, 99);
  std::vector<std::thread> ts;
  for (int t = 0; t < readers; ++t)
    ts.emplace_back([&, t] {
      for (std::size_t i = static_cast<std::size_t>(t); !stop; i += 7) {
        auto r = idx.search(queries[i % queries.size()], 5);
        if (!well_formed(r, 5, id_limit)) bad = true;
        ++searches;
      }
    });
  writer();
  stop = true;
  for (auto& t : ts) t.join();
  ok = !bad;
  return searches;
}

}  // namespace

TEST_CASE("parallel_for visits every index exactly once, for any thread count") {
  for (std::size_t threads : {0u, 1u, 2u, 7u, 64u})
    for (std::size_t n : {0u, 1u, 5u, 1000u}) {
      std::vector<std::atomic<int>> hits(n);
      parallel_for(n, threads, [&](std::size_t i) { ++hits[i]; });
      for (auto& h : hits) CHECK(h == 1);
    }
}

TEST_CASE("parallel_for rethrows the first exception and stops early") {
  std::atomic<int> ran{0};
  CHECK_THROWS_AS(parallel_for(100000, 4, [&](std::size_t i) {
    ++ran;
    if (i == 10) throw std::runtime_error("boom");
  }), std::runtime_error);
  CHECK(ran < 100000);
}

TEST_CASE("hnsw: searches during inserts are well formed, and the result equals a serial build") {
  auto data = make_vectors(1500, 1);
  HnswIndex live(kDim, Metric::L2, {.m = 8, .ef_construction = 50, .seed = 3});
  HnswIndex serial(kDim, Metric::L2, {.m = 8, .ef_construction = 50, .seed = 3});
  for (std::size_t i = 0; i < 20; ++i) { live.add(i, data[i]); serial.add(i, data[i]); }
  bool ok = false;
  auto searches = with_readers(live, 4, data.size(), [&] {
    for (std::size_t i = 20; i < data.size(); ++i) live.add(i, data[i]);
  }, ok);
  CHECK(ok);
  CHECK(searches > 0);
  for (std::size_t i = 20; i < data.size(); ++i) serial.add(i, data[i]);
  // One writer means insertion order is fixed, so concurrent readers must not have changed
  // the graph: it is identical to the serially built one.
  auto qs = make_vectors(40, 5);
  for (auto& q : qs) {
    auto a = live.search(q, 10, 60), b = serial.search(q, 10, 60);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) { CHECK(a[i].id == b[i].id); CHECK(a[i].distance == b[i].distance); }
  }
  CHECK(live.mean_degree0() == serial.mean_degree0());
}

TEST_CASE("hnsw: several writers at once lose nothing, and a duplicate id is accepted exactly once") {
  auto data = make_vectors(800, 2);
  HnswIndex idx(kDim, Metric::L2, {.m = 8, .ef_construction = 40});
  std::atomic<int> dup_ok{0};
  std::vector<std::thread> ts;
  for (int t = 0; t < 4; ++t)
    ts.emplace_back([&, t] {
      for (std::size_t i = static_cast<std::size_t>(t); i < data.size(); i += 4) idx.add(i, data[i]);
      try { idx.add(100000, data[0]); ++dup_ok; } catch (const std::invalid_argument&) {}
    });
  for (auto& t : ts) t.join();
  CHECK(idx.size() == data.size() + 1);
  CHECK(dup_ok == 1);
  // Every stored vector finds itself.
  for (std::size_t i = 0; i < data.size(); i += 37) {
    auto r = idx.search(data[i], 1, 200);
    REQUIRE(!r.empty());
    CHECK(r[0].distance == 0.f);
  }
}

TEST_CASE("hnsw: save during inserts writes a consistent loadable snapshot") {
  auto data = make_vectors(600, 4);
  HnswIndex idx(kDim, Metric::Cosine, {.m = 8, .ef_construction = 40});
  for (std::size_t i = 0; i < 50; ++i) idx.add(i, data[i]);
  const std::string path = "/tmp/vecdex_conc_" + std::to_string(::getpid());
  std::thread writer([&] { for (std::size_t i = 50; i < data.size(); ++i) idx.add(i, data[i]); });
  std::size_t last = 0;
  for (int s = 0; s < 5; ++s) {
    idx.save(path);
    HnswIndex copy = HnswIndex::load(path);  // would throw FormatError if the snapshot were torn
    CHECK(copy.size() >= 50);
    CHECK(copy.size() >= last);
    last = copy.size();
    CHECK(well_formed(copy.search(data[0], 5, 30), 5, data.size()));
  }
  writer.join();
  std::remove(path.c_str());
}

TEST_CASE("flat: searches during inserts are well formed; concurrent writers lose nothing") {
  auto data = make_vectors(3000, 6);
  FlatIndex idx(kDim, Metric::InnerProduct);
  for (std::size_t i = 0; i < 10; ++i) idx.add(i, data[i]);
  bool ok = false;
  const std::string fpath = "/tmp/vecdex_conc_flat_" + std::to_string(::getpid());
  auto searches = with_readers(idx, 4, data.size(), [&] {
    std::vector<std::thread> ws;
    for (int t = 0; t < 2; ++t)
      ws.emplace_back([&, t] { for (std::size_t i = 10 + static_cast<std::size_t>(t); i < data.size(); i += 2) idx.add(i, data[i]); });
    for (int s = 0; s < 3; ++s) {  // saves racing with the adds and searches
      idx.save(fpath);
      FlatIndex copy = FlatIndex::load(fpath);
      CHECK(copy.size() >= 10);
    }
    for (auto& w : ws) w.join();
  }, ok);
  std::remove(fpath.c_str());
  CHECK(ok);
  CHECK(searches > 0);
  CHECK(idx.size() == data.size());
}

TEST_CASE("parallel batch search equals serial search") {
  auto data = make_vectors(1000, 8);
  HnswIndex idx(kDim, Metric::L2, {.m = 8, .ef_construction = 50});
  for (std::size_t i = 0; i < data.size(); ++i) idx.add(i, data[i]);
  auto qs = make_vectors(200, 9);
  std::vector<std::vector<Neighbor>> par(qs.size()), ser(qs.size());
  parallel_for(qs.size(), 4, [&](std::size_t i) { par[i] = idx.search(qs[i], 10, 50); });
  for (std::size_t i = 0; i < qs.size(); ++i) ser[i] = idx.search(qs[i], 10, 50);
  for (std::size_t i = 0; i < qs.size(); ++i) {
    REQUIRE(par[i].size() == ser[i].size());
    for (std::size_t j = 0; j < par[i].size(); ++j) CHECK(par[i][j].id == ser[i][j].id);
  }
}
