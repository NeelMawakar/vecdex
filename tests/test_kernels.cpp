#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "vecdex/kernels.hpp"

using namespace vecdex;

namespace {

// Reference in double precision, plus the sum of |terms|, which bounds the
// rounding error of any float summation order.
struct Ref {
  double l2, dot, aa, bb, mag;
};

Ref reference(const float* a, const float* b, std::size_t n) {
  Ref r{};
  for (std::size_t i = 0; i < n; ++i) {
    double x = a[i], y = b[i];
    r.l2 += (x - y) * (x - y);
    r.dot += x * y;
    r.aa += x * x;
    r.bb += y * y;
    r.mag += std::abs(x * y) + x * x + y * y;
  }
  return r;
}

bool close(double got, double want, double mag) {
  // Each float add can lose ~2^-24 of the running magnitude; allow a margin.
  double tol = 1e-6 * mag + 1e-12;
  return std::abs(got - want) <= tol;
}

std::vector<Isa> supported() {
  std::vector<Isa> v{Isa::Scalar};
  if (isa_supported(Isa::Avx2)) v.push_back(Isa::Avx2);
  return v;
}

}  // namespace

TEST_CASE("every supported kernel matches a double-precision reference") {
  std::mt19937 rng(7);
  std::normal_distribution<float> g(0, 3);
  // Lengths cover empty, shorter than one vector, every tail size, the 32-wide
  // unrolled loop and its boundaries.
  std::vector<std::size_t> lens;
  for (std::size_t n = 0; n <= 70; ++n) lens.push_back(n);
  lens.insert(lens.end(), {95, 96, 97, 127, 128, 129, 1000, 1023});

  for (Isa isa : supported()) {
    const Kernels& k = kernels_for(isa);
    for (std::size_t n : lens) {
      for (std::size_t off : {0u, 1u, 3u}) {  // misaligned starts
        std::vector<float> a(off + n), b(off + n);  // exact size: ASan catches over-reads
        for (auto& x : a) x = g(rng);
        for (auto& x : b) x = g(rng);
        const float *pa = a.data() + off, *pb = b.data() + off;
        Ref r = reference(pa, pb, n);
        INFO("isa=" << isa_name(isa) << " n=" << n << " off=" << off);
        REQUIRE(close(k.l2sq(pa, pb, n), r.l2, r.mag));
        REQUIRE(close(k.dot(pa, pb, n), r.dot, r.mag));
        float ab, aa, bb;
        k.dot_norms(pa, pb, n, &ab, &aa, &bb);
        REQUIRE(close(ab, r.dot, r.mag));
        REQUIRE(close(aa, r.aa, r.mag));
        REQUIRE(close(bb, r.bb, r.mag));
      }
    }
  }
}

TEST_CASE("AVX2 distances agree with the scalar reference for every metric") {
  if (!isa_supported(Isa::Avx2)) SKIP("AVX2 not available on this machine");
  std::mt19937 rng(11);
  std::normal_distribution<float> g;
  const Kernels& s = kernels_for(Isa::Scalar);
  const Kernels& v = kernels_for(Isa::Avx2);
  for (std::size_t n : {1u, 7u, 8u, 33u, 128u, 300u}) {
    std::vector<float> a(n), b(n);
    for (auto& x : a) x = g(rng);
    for (auto& x : b) x = g(rng);
    for (Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
      float want = distance(m, a.data(), b.data(), n);  // plain loops
      REQUIRE(distance(s, m, a.data(), b.data(), n) == want);
      REQUIRE(std::abs(distance(v, m, a.data(), b.data(), n) - want) <= 1e-5f * (1.0f + std::abs(want)));
    }
  }
}

TEST_CASE("cosine of a zero vector is 1 in every kernel") {
  for (Isa isa : supported()) {
    std::vector<float> z(19, 0.0f), a(19, 1.0f);
    const Kernels& k = kernels_for(isa);
    REQUIRE(distance(k, Metric::Cosine, z.data(), a.data(), 19) == 1.0f);
    REQUIRE(distance(k, Metric::Cosine, a.data(), z.data(), 19) == 1.0f);
    REQUIRE(distance(k, Metric::Cosine, z.data(), z.data(), 19) == 1.0f);
  }
}

TEST_CASE("large values do not overflow into NaN for moderate inputs") {
  for (Isa isa : supported()) {
    std::vector<float> a(64, 1e15f), b(64, -1e15f);
    float d = kernels_for(isa).l2sq(a.data(), b.data(), 64);
    REQUIRE(std::isfinite(d));
    REQUIRE(d > 1e30f);
  }
}

TEST_CASE("dispatch") {
  REQUIRE(isa_supported(Isa::Scalar));
  REQUIRE(isa_supported(best_kernels().isa));
  REQUIRE(&kernels_for(best_kernels().isa) == &best_kernels());
  if (!isa_supported(Isa::Avx2)) REQUIRE_THROWS_AS(kernels_for(Isa::Avx2), std::invalid_argument);
  else REQUIRE(best_kernels().isa == Isa::Avx2);
}
