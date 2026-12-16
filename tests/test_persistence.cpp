#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "vecdex/flat_index.hpp"
#include "vecdex/hnsw_index.hpp"
#include "vecdex/storage.hpp"

using namespace vecdex;

namespace {

struct TempFile {
  std::string path;
  explicit TempFile(const char* tag) {
    path = std::string("/tmp/vecdex_test_") + tag + "_" + std::to_string(::getpid());
    std::remove(path.c_str());
  }
  ~TempFile() { std::remove(path.c_str()); std::remove((path + ".tmp").c_str()); }
};

std::vector<float> rand_vec(std::mt19937& g, std::size_t dim) {
  std::normal_distribution<float> n;
  std::vector<float> v(dim);
  for (auto& x : v) x = n(g);
  return v;
}

std::vector<unsigned char> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}
void spit(const std::string& p, const std::vector<unsigned char>& b) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// Recomputes both checksums after a test edits the bytes, so that the structural checks
// (not just the checksums) are what has to reject the file.
void fix_checksums(std::vector<unsigned char>& b) {
  std::uint32_t pc = crc32(b.data() + format::kHeaderSize, b.size() - format::kHeaderSize);
  std::memcpy(&b[format::kPayloadCrcOffset], &pc, 4);
  std::memset(&b[format::kHeaderCrcOffset], 0, 4);
  std::uint32_t hc = crc32(b.data(), format::kHeaderSize);
  std::memcpy(&b[format::kHeaderCrcOffset], &hc, 4);
}

constexpr std::size_t kDim = 8;

HnswIndex make_hnsw(std::size_t n, Metric m = Metric::L2) {
  std::mt19937 g(5);
  HnswIndex idx(kDim, m, {.m = 6, .ef_construction = 30, .seed = 7});
  for (std::size_t i = 0; i < n; ++i) idx.add(1000 + i, rand_vec(g, kDim));
  return idx;
}

bool same(const std::vector<Neighbor>& a, const std::vector<Neighbor>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].id != b[i].id || a[i].distance != b[i].distance) return false;
  return true;
}

}  // namespace

TEST_CASE("crc32 matches the published check value") {
  CHECK(crc32("123456789", 9) == 0xCBF43926u);
  CHECK(crc32("", 0) == 0);
  CHECK(crc32("6789", 4, crc32("12345", 5)) == 0xCBF43926u);  // chunked
}

TEST_CASE("flat index round trip, every metric") {
  for (Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
    std::mt19937 g(1);
    FlatIndex a(kDim, m);
    for (std::uint64_t i = 0; i < 100; ++i) a.add(i * 3, rand_vec(g, kDim));
    TempFile t("flat");
    a.save(t.path);
    FlatIndex b = FlatIndex::load(t.path);
    CHECK(b.is_mapped());
    CHECK(b.size() == 100);
    CHECK(b.metric() == m);
    CHECK(b.dim() == kDim);
    for (int q = 0; q < 20; ++q) {
      auto v = rand_vec(g, kDim);
      CHECK(same(a.search(v, 7), b.search(v, 7)));
    }
  }
}

TEST_CASE("hnsw round trip gives identical results and identical future inserts") {
  for (Metric m : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
    HnswIndex a = make_hnsw(300, m);
    TempFile t("hnsw");
    a.save(t.path);
    HnswIndex b = HnswIndex::load(t.path);
    CHECK(b.is_mapped());
    CHECK(b.size() == a.size());
    CHECK(b.max_level() == a.max_level());
    CHECK(b.params().m == 6);
    CHECK(b.params().seed == 7);
    std::mt19937 g(99);
    for (int q = 0; q < 30; ++q) {
      auto v = rand_vec(g, kDim);
      CHECK(same(a.search(v, 10, 40), b.search(v, 10, 40)));
    }
    // The saved random state continues the same level sequence, so both graphs stay equal.
    for (std::uint64_t i = 0; i < 50; ++i) {
      auto v = rand_vec(g, kDim);
      a.add(5000 + i, v);
      b.add(5000 + i, v);
    }
    CHECK(!b.is_mapped());  // first add copied the vectors out of the mapping
    for (int q = 0; q < 30; ++q) {
      auto v = rand_vec(g, kDim);
      CHECK(same(a.search(v, 10, 40), b.search(v, 10, 40)));
    }
    CHECK(a.mean_degree0() == b.mean_degree0());
  }
}

TEST_CASE("empty and single-element indexes round trip") {
  TempFile t("tiny");
  HnswIndex e(kDim, Metric::L2);
  e.save(t.path);
  HnswIndex e2 = HnswIndex::load(t.path);
  CHECK(e2.size() == 0);
  CHECK(e2.search(std::vector<float>(kDim, 0.f), 3).empty());
  e2.add(1, std::vector<float>(kDim, 1.f));
  CHECK(e2.search(std::vector<float>(kDim, 0.f), 3).size() == 1);

  FlatIndex f(kDim, Metric::L2);
  f.save(t.path);
  CHECK(FlatIndex::load(t.path).size() == 0);
  f.add(9, std::vector<float>(kDim, 2.f));
  f.save(t.path);
  CHECK(FlatIndex::load(t.path).search(std::vector<float>(kDim, 2.f), 1)[0].id == 9);
}

TEST_CASE("a loaded flat index can be extended and saved again") {
  std::mt19937 g(3);
  FlatIndex a(kDim, Metric::L2);
  for (std::uint64_t i = 0; i < 10; ++i) a.add(i, rand_vec(g, kDim));
  TempFile t("again");
  a.save(t.path);
  FlatIndex b = FlatIndex::load(t.path);
  b.add(100, rand_vec(g, kDim));
  CHECK_THROWS_AS(b.add(3, rand_vec(g, kDim)), std::invalid_argument);  // ids carried over
  b.save(t.path);  // overwrites the file b was mapped from; must be safe
  CHECK(FlatIndex::load(t.path).size() == 11);
}

TEST_CASE("saving over a file that is currently mapped leaves the mapped index intact") {
  HnswIndex a = make_hnsw(100);
  TempFile t("overwrite");
  a.save(t.path);
  HnswIndex mapped = HnswIndex::load(t.path);
  std::vector<float> q(kDim, 0.5f);
  auto before = mapped.search(q, 5, 30);
  make_hnsw(10).save(t.path);  // rename replaces the file; the old inode stays mapped
  CHECK(same(before, mapped.search(q, 5, 30)));
  CHECK(HnswIndex::load(t.path).size() == 10);
}

TEST_CASE("io errors are reported, not crashed on") {
  CHECK_THROWS_AS(FlatIndex::load("/nonexistent/dir/x.vdx"), IoError);
  HnswIndex a = make_hnsw(5);
  CHECK_THROWS_AS(a.save("/nonexistent/dir/x.vdx"), IoError);
}

TEST_CASE("wrong kind, bad magic and a future version are rejected with clear errors") {
  TempFile t("kind");
  make_hnsw(20).save(t.path);
  CHECK_THROWS_AS(FlatIndex::load(t.path), FormatError);
  FlatIndex f(kDim, Metric::L2);
  f.save(t.path);
  CHECK_THROWS_AS(HnswIndex::load(t.path), FormatError);

  auto b = slurp(t.path);
  auto bad = b;
  bad[0] = 'X';
  spit(t.path, bad);
  CHECK_THROWS_WITH(FlatIndex::load(t.path), Catch::Matchers::ContainsSubstring("magic"));
  bad = b;
  bad[8] = 9;  // a version this build does not know
  fix_checksums(bad);
  spit(t.path, bad);
  CHECK_THROWS_WITH(FlatIndex::load(t.path), Catch::Matchers::ContainsSubstring("version"));
}

TEST_CASE("every truncation of a file is rejected") {
  TempFile t("trunc");
  make_hnsw(40).save(t.path);
  auto b = slurp(t.path);
  for (std::size_t len = 0; len < b.size(); ++len) {
    spit(t.path, {b.begin(), b.begin() + static_cast<std::ptrdiff_t>(len)});
    INFO("length " << len);
    CHECK_THROWS_AS(HnswIndex::load(t.path), FormatError);
  }
  auto longer = b;
  longer.push_back(0);
  spit(t.path, longer);
  CHECK_THROWS_AS(HnswIndex::load(t.path), FormatError);
}

TEST_CASE("changing any single byte is detected by the checksums") {
  TempFile t("flip");
  make_hnsw(30).save(t.path);
  const auto b = slurp(t.path);
  std::size_t missed = 0;
  for (std::size_t i = 0; i < b.size(); ++i)
    for (unsigned char x : {std::uint8_t{0x01}, std::uint8_t{0x80}, std::uint8_t{0xFF}}) {
      auto m = b;
      m[i] = static_cast<unsigned char>(m[i] ^ x);
      spit(t.path, m);
      try {
        HnswIndex::load(t.path);
        ++missed;
      } catch (const FormatError&) {}
    }
  CHECK(missed == 0);
}

TEST_CASE("fuzz: corrupt files with valid checksums load cleanly or throw FormatError") {
  // This is what the structural checks are for. Run under AddressSanitizer in CI, any
  // out-of-bounds read while loading or searching a damaged graph fails the test.
  TempFile t("fuzz");
  HnswIndex src = make_hnsw(60);
  src.save(t.path);
  const auto orig = slurp(t.path);
  std::mt19937 g(12345);
  std::size_t rejected = 0, accepted = 0;
  for (int iter = 0; iter < 3000; ++iter) {
    auto m = orig;
    const int edits = 1 + static_cast<int>(g() % 4);
    for (int e = 0; e < edits; ++e) {
      // Bias towards the header and the graph, where structure lives.
      std::size_t pos = (g() % 2) ? g() % format::kHeaderSize : g() % m.size();
      switch (g() % 3) {
        case 0: m[pos] = static_cast<unsigned char>(g()); break;
        case 1: m[pos] = static_cast<unsigned char>(m[pos] ^ (1u << (g() % 8))); break;
        default: if (pos + 4 <= m.size()) { std::uint32_t v = g() % 3 ? static_cast<std::uint32_t>(g() % 100) : static_cast<std::uint32_t>(g()); std::memcpy(&m[pos], &v, 4); }
      }
    }
    fix_checksums(m);
    spit(t.path, m);
    try {
      HnswIndex idx = HnswIndex::load(t.path);
      ++accepted;
      std::vector<float> q(kDim, 0.1f);
      auto r = idx.search(q, 5, 20);  // must not read out of bounds
      for (const auto& n : r) CHECK(n.distance == n.distance);
    } catch (const FormatError&) {
      ++rejected;
    }
  }
  CHECK(rejected > 0);
  INFO("accepted " << accepted << " rejected " << rejected);
}

TEST_CASE("fuzz: flat files with valid checksums load cleanly or throw FormatError") {
  TempFile t("fuzzflat");
  std::mt19937 g(4242);
  FlatIndex src(kDim, Metric::Cosine);
  for (std::uint64_t i = 0; i < 40; ++i) src.add(i, rand_vec(g, kDim));
  src.save(t.path);
  const auto orig = slurp(t.path);
  std::size_t rejected = 0;
  for (int iter = 0; iter < 2000; ++iter) {
    auto m = orig;
    for (int e = 0, n = 1 + static_cast<int>(g() % 3); e < n; ++e)
      m[(g() % 2) ? g() % format::kHeaderSize : g() % m.size()] = static_cast<unsigned char>(g());
    fix_checksums(m);
    spit(t.path, m);
    try {
      FlatIndex idx = FlatIndex::load(t.path);
      idx.search(std::vector<float>(kDim, 0.3f), 5);
    } catch (const FormatError&) { ++rejected; }
  }
  CHECK(rejected > 0);
}

TEST_CASE("add then save on a loaded hnsw index") {
  TempFile t("addsave");
  make_hnsw(50).save(t.path);
  HnswIndex b = HnswIndex::load(t.path);
  std::mt19937 g(8);
  b.add(777, rand_vec(g, kDim));
  b.save(t.path);
  HnswIndex c = HnswIndex::load(t.path);
  CHECK(c.size() == 51);
  auto q = rand_vec(g, kDim);
  CHECK(same(b.search(q, 5, 30), c.search(q, 5, 30)));
}

TEST_CASE("fuzz: random bytes and short files") {
  TempFile t("junk");
  std::mt19937 g(77);
  for (int iter = 0; iter < 200; ++iter) {
    std::vector<unsigned char> b(g() % 600);
    for (auto& x : b) x = static_cast<unsigned char>(g());
    if (iter % 2 && b.size() >= 8) std::memcpy(b.data(), "VECDEXIX", 8);
    spit(t.path, b);
    CHECK_THROWS_AS(HnswIndex::load(t.path), FormatError);
    CHECK_THROWS_AS(FlatIndex::load(t.path), FormatError);
  }
}

TEST_CASE("targeted structural damage is rejected even with valid checksums") {
  TempFile t("struct");
  make_hnsw(30).save(t.path);
  const auto orig = slurp(t.path);
  auto put32 = [&](std::vector<unsigned char>& b, std::size_t off, std::uint32_t v) { std::memcpy(&b[off], &v, 4); };
  auto try_load = [&](std::vector<unsigned char> b) {
    fix_checksums(b);
    spit(t.path, b);
    return HnswIndex::load(t.path);
  };
  // header fields: entry point, top level, m, metric, dim, count
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, 52, 9999); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, 48, 77); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, 32, 1); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, 16, 9); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, 20, 0); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, 24, 0xFFFFFFFF); put32(b, 28, 0xFFFFFFFF); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, 24, 31); return b; }()), FormatError);
  // two vectors sharing an id
  CHECK_THROWS_AS(try_load([&] { auto b = orig; std::memcpy(&b[192 + 8], &b[192], 8); return b; }()), FormatError);
  // a NaN vector component
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, 448, 0x7FC00000u); return b; }()), FormatError);
  // the first node's level count and first degree
  std::uint64_t links_off;
  std::memcpy(&links_off, &orig[88], 8);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, links_off, 0); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, links_off, 1000); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, links_off + 4, 1000000); return b; }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; put32(b, links_off + 8, 30); return b; }()), FormatError);  // link past the end
  // section lengths that wrap around u64 (found by review): rng_len huge, links_len chosen so
  // that rng_off + rng_len wraps back to the real file size
  CHECK_THROWS_AS(try_load([&] {
    auto b = orig;
    std::uint64_t ll, rl, big = std::uint64_t{1} << 62;
    std::memcpy(&ll, &b[96], 8);
    std::memcpy(&rl, &b[112], 8);
    std::uint64_t nl = ll + rl - big, nrl = big, off;
    std::memcpy(&off, &b[88], 8);
    std::uint64_t nro = off + nl;
    std::memcpy(&b[96], &nl, 8); std::memcpy(&b[112], &nrl, 8); std::memcpy(&b[104], &nro, 8);
    return b;
  }()), FormatError);
  CHECK_THROWS_AS(try_load([&] { auto b = orig; std::uint64_t v = ~std::uint64_t{0}; std::memcpy(&b[112], &v, 8); return b; }()), FormatError);
  // unmodified file still loads
  CHECK(try_load(orig).size() == 30);
}
