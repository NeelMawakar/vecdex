// Measures how tombstones and filters affect HNSW recall and speed.
//   cmake -S . -B build -DVECDEX_BUILD_TOOLS=ON && cmake --build build --target measure_deletes
//   ./build/measure_deletes [n] [dim]
// Data is synthetic (20 Gaussian clusters); ground truth is FlatIndex over the live or
// accepted vectors. Prints Markdown tables. Single thread; times are wall-clock per query.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

#include "vecdex/flat_index.hpp"
#include "vecdex/hnsw_index.hpp"

using namespace vecdex;
using Clock = std::chrono::steady_clock;

namespace {
std::vector<std::vector<float>> clustered(std::size_t n, std::size_t dim, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.f, 1.f);
  std::mt19937 crng(123);  // cluster centres are shared by data and queries
  std::vector<std::vector<float>> centres(20, std::vector<float>(dim));
  for (auto& c : centres) for (auto& x : c) x = 4.f * g(crng);
  std::vector<std::vector<float>> out(n, std::vector<float>(dim));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t d = 0; d < dim; ++d) out[i][d] = centres[i % 20][d] + g(rng);
  return out;
}

struct Result { double recall, us; };

template <class Search, class Truth>
Result run(const std::vector<std::vector<float>>& queries, Search search, Truth truth) {
  double hit = 0, total = 0;
  double secs = 0;
  for (auto& q : queries) {
    auto t0 = Clock::now();
    auto got = search(q);
    secs += std::chrono::duration<double>(Clock::now() - t0).count();
    std::set<std::uint64_t> t;
    for (auto& r : truth(q)) t.insert(r.id);
    for (auto& r : got) hit += static_cast<double>(t.count(r.id));
    total += static_cast<double>(t.size());
  }
  return {total ? hit / total : 1.0, secs / static_cast<double>(queries.size()) * 1e6};
}
}  // namespace

int main(int argc, char** argv) {
  const std::size_t n = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 20000;
  const std::size_t dim = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 32;
  const std::size_t k = 10, nq = 200;
  auto data = clustered(n, dim, 1);
  auto queries = clustered(nq, dim, 2);
  std::printf("n=%zu dim=%zu k=%zu queries=%zu  (HNSW m=16 ef_construction=200, L2, seed 42)\n\n", n, dim, k, nq);

  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) order[i] = i;
  std::shuffle(order.begin(), order.end(), std::mt19937(7));  // which ids are deleted first

  HnswIndex h(dim, Metric::L2, {});
  FlatIndex all(dim, Metric::L2);
  auto t0 = Clock::now();
  for (std::size_t i = 0; i < n; ++i) { h.add(i, data[i]); all.add(i, data[i]); }
  std::printf("build: %.1f s\n\n", std::chrono::duration<double>(Clock::now() - t0).count());

  std::printf("### Deleted fraction (ef = 50 and 200)\n\n");
  std::printf("| deleted | recall@10 ef=50 | us/query ef=50 | recall@10 ef=200 | us/query ef=200 | compacted recall ef=50 | compacted us/query ef=50 |\n|---|---|---|---|---|---|---|\n");
  std::size_t removed = 0;
  for (double frac : {0.0, 0.1, 0.3, 0.5, 0.7, 0.9}) {
    const auto target = static_cast<std::size_t>(frac * static_cast<double>(n));
    for (; removed < target; ++removed) h.remove(order[removed]);
    FlatIndex live(dim, Metric::L2);
    for (std::size_t j = removed; j < n; ++j) live.add(order[j], data[order[j]]);
    auto truth = [&](const std::vector<float>& q) { return live.search(q, k); };
    auto r50 = run(queries, [&](auto& q) { return h.search(q, k, 50); }, truth);
    auto r200 = run(queries, [&](auto& q) { return h.search(q, k, 200); }, truth);
    HnswIndex c = h.compacted();
    auto rc = run(queries, [&](auto& q) { return c.search(q, k, 50); }, truth);
    std::printf("| %.0f%% | %.3f | %.0f | %.3f | %.0f | %.3f | %.0f |\n", frac * 100, r50.recall, r50.us,
                r200.recall, r200.us, rc.recall, rc.us);
    std::fflush(stdout);
  }

  // Filters on a fresh, delete-free index.
  HnswIndex f(dim, Metric::L2, {});
  for (std::size_t i = 0; i < n; ++i) f.add(i, data[i]);
  std::printf("\n### Filter selectivity (ids chosen at random, unrelated to position; no deletes)\n\n");
  std::printf("| ids accepted | recall@10 ef=50 | us/query ef=50 | recall@10 ef=200 | us/query ef=200 | exact scan us/query |\n|---|---|---|---|---|---|\n");
  for (std::size_t one_in : {1u, 2u, 10u, 100u, 1000u}) {
    // a pseudo-random but fixed subset: id passes if hash(id) % one_in == 0
    auto pass = [one_in](std::uint64_t id) { return (id * 0x9E3779B97F4A7C15ull >> 20) % one_in == 0; };
    auto truth = [&](const std::vector<float>& q) { return all.search(q, k, pass); };
    auto r50 = run(queries, [&](auto& q) { return f.search(q, k, 50, pass); }, truth);
    auto r200 = run(queries, [&](auto& q) { return f.search(q, k, 200, pass); }, truth);
    auto scan = run(queries, [&](auto& q) { return all.search(q, k, pass); }, truth);
    std::size_t accepted = 0;
    for (std::size_t i = 0; i < n; ++i) accepted += pass(i);
    std::printf("| %.2f%% (%zu) | %.3f | %.0f | %.3f | %.0f | %.0f |\n",
                100.0 * static_cast<double>(accepted) / static_cast<double>(n), accepted, r50.recall, r50.us,
                r200.recall, r200.us, scan.us);
    std::fflush(stdout);
  }
}
