// Recall and memory of PqIndex against FlatIndex. Usage: measure_pq [n] [dim] [clusters]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "vecdex/flat_index.hpp"
#include "vecdex/pq.hpp"

using namespace vecdex;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
  std::size_t n = argc > 1 ? std::strtoul(argv[1], 0, 10) : 20000;
  std::size_t dim = argc > 2 ? std::strtoul(argv[2], 0, 10) : 64;
  std::size_t clusters = argc > 3 ? std::strtoul(argv[3], 0, 10) : 100;  // 0 = pure Gaussian
  std::mt19937 rng(42);
  std::normal_distribution<float> g(0, 1);
  std::vector<float> centres(std::max<std::size_t>(clusters, 1) * dim);
  for (float& c : centres) c = g(rng);
  auto make = [&](std::size_t count) {
    std::vector<float> v(count * dim);
    for (std::size_t i = 0; i < count; ++i)
      for (std::size_t d = 0; d < dim; ++d)
        v[i * dim + d] = (clusters ? centres[(rng() % clusters) * dim + d] : 0.0f) +
                         (clusters ? 0.5f : 1.0f) * g(rng);
    return v;
  };
  auto data = make(n);
  auto qs = make(200);
  FlatIndex flat(dim, Metric::L2);
  for (std::size_t i = 0; i < n; ++i) flat.add(i, {&data[i * dim], dim});
  std::vector<std::vector<Neighbor>> truth;
  auto t0 = Clock::now();
  for (std::size_t q = 0; q < 200; ++q) truth.push_back(flat.search({&qs[q * dim], dim}, 10));
  double flat_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / 200;
  std::printf("n=%zu dim=%zu clusters=%zu L2 k=10; flat: %zu bytes/vector, %.0f us/query, recall 1\n", n,
              dim, clusters, dim * 4 + 8, flat_us);
  std::printf("%4s %10s %10s %9s %10s\n", "m", "bytes/vec", "train s", "recall@10", "us/query");
  for (std::size_t m : {4, 8, 16, 32}) {
    if (dim % m) continue;
    PqIndex pq(dim, Metric::L2, m, 1);
    auto a = Clock::now();
    pq.train(data);
    double train = std::chrono::duration<double>(Clock::now() - a).count();
    for (std::size_t i = 0; i < n; ++i) pq.add(i, {&data[i * dim], dim});
    double hit = 0;
    auto b = Clock::now();
    std::vector<std::vector<Neighbor>> got;
    for (std::size_t q = 0; q < 200; ++q) got.push_back(pq.search({&qs[q * dim], dim}, 10));
    double us = std::chrono::duration<double, std::micro>(Clock::now() - b).count() / 200;
    for (std::size_t q = 0; q < 200; ++q)
      for (auto& x : got[q]) for (auto& t : truth[q]) if (x.id == t.id) { hit += 1; break; }
    std::printf("%4zu %10zu %10.1f %9.3f %10.0f\n", m, pq.bytes_per_vector(), train, hit / 2000, us);
  }
}
