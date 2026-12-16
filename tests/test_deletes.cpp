#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <set>
#include <thread>
#include <unordered_set>
#include <vector>

#include "vecdex/flat_index.hpp"
#include "vecdex/hnsw_index.hpp"
#include "vecdex/storage.hpp"

using namespace vecdex;

namespace {

constexpr std::size_t kDim = 12;

std::vector<std::vector<float>> random_vectors(std::size_t n, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> nd;
  std::vector<std::vector<float>> out(n, std::vector<float>(kDim));
  for (auto& v : out) for (auto& x : v) x = nd(g);
  return out;
}

struct TempFile {
  std::string path;
  explicit TempFile(const char* tag) {
    path = std::string("/tmp/vecdex_del_") + tag + "_" + std::to_string(::getpid());
    std::remove(path.c_str());
  }
  ~TempFile() { std::remove(path.c_str()); }
};

std::vector<unsigned char> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}
void spit(const std::string& p, const std::vector<unsigned char>& b) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}
void fix_checksums(std::vector<unsigned char>& b) {
  std::uint32_t pc = crc32(b.data() + format::kHeaderSize, b.size() - format::kHeaderSize);
  std::memcpy(&b[format::kPayloadCrcOffset], &pc, 4);
  std::memset(&b[format::kHeaderCrcOffset], 0, 4);
  std::uint32_t hc = crc32(b.data(), format::kHeaderSize);
  std::memcpy(&b[format::kHeaderCrcOffset], &hc, 4);
}

double recall(const std::vector<Neighbor>& truth, const std::vector<Neighbor>& got) {
  std::set<std::uint64_t> t;
  for (auto& r : truth) t.insert(r.id);
  std::size_t hit = 0;
  for (auto& r : got) hit += t.count(r.id);
  return truth.empty() ? 1.0 : static_cast<double>(hit) / static_cast<double>(truth.size());
}

bool same(const std::vector<Neighbor>& a, const std::vector<Neighbor>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].id != b[i].id || a[i].distance != b[i].distance) return false;
  return true;
}

}  // namespace

TEST_CASE("flat remove: results match an index that never held the vector") {
  auto data = random_vectors(300, 1);
  FlatIndex a(kDim, Metric::L2), b(kDim, Metric::L2);
  for (std::size_t i = 0; i < 300; ++i) a.add(i, data[i]);
  std::unordered_set<std::uint64_t> gone;
  for (std::size_t i = 0; i < 300; i += 3) gone.insert(i);
  gone.insert(299);  // the last slot takes the no-swap path
  for (auto id : gone) REQUIRE(a.remove(id));
  for (std::size_t i = 0; i < 300; ++i) if (!gone.count(i)) b.add(i, data[i]);
  CHECK(a.size() == b.size());
  for (auto& q : random_vectors(30, 2)) CHECK(same(a.search(q, 10), b.search(q, 10)));
  CHECK_FALSE(a.remove(0));    // already gone
  CHECK_FALSE(a.remove(9999));  // never there
}

TEST_CASE("flat: a removed id can be added again, with a new vector") {
  FlatIndex f(2, Metric::L2);
  f.add(1, std::vector<float>{0, 0});
  f.add(2, std::vector<float>{5, 5});
  REQUIRE(f.remove(1));
  f.add(1, std::vector<float>{9, 9});
  auto r = f.search(std::vector<float>{9, 9}, 1);
  REQUIRE(r.size() == 1);
  CHECK(r[0].id == 1);
  CHECK(r[0].distance == 0.f);
  while (f.size() > 0) REQUIRE(f.remove(f.search(std::vector<float>{0, 0}, 1)[0].id));
  CHECK(f.search(std::vector<float>{0, 0}, 3).empty());
}

TEST_CASE("flat: remove from a memory-mapped index, then save and load again") {
  auto data = random_vectors(50, 3);
  TempFile t("flatmap");
  {
    FlatIndex f(kDim, Metric::Cosine);
    for (std::size_t i = 0; i < 50; ++i) f.add(i, data[i]);
    f.save(t.path);
  }
  auto m = FlatIndex::load(t.path);
  REQUIRE(m.is_mapped());
  REQUIRE(m.remove(0));
  CHECK(m.size() == 49);
  auto r = m.search(data[0], 49);
  for (auto& n : r) CHECK(n.id != 0);
  m.save(t.path);
  auto again = FlatIndex::load(t.path);
  CHECK(same(again.search(data[7], 10), m.search(data[7], 10)));
}

TEST_CASE("flat filter gives the exact top k of the accepted ids") {
  auto data = random_vectors(400, 4);
  FlatIndex f(kDim, Metric::L2), only_even(kDim, Metric::L2);
  for (std::size_t i = 0; i < 400; ++i) {
    f.add(i, data[i]);
    if (i % 2 == 0) only_even.add(i, data[i]);
  }
  auto even = [](std::uint64_t id) { return id % 2 == 0; };
  for (auto& q : random_vectors(20, 5)) CHECK(same(f.search(q, 10, even), only_even.search(q, 10)));
  CHECK(f.search(data[0], 5, [](std::uint64_t) { return false; }).empty());
  CHECK(f.search(data[0], 5, [](std::uint64_t id) { return id == 77; }).size() == 1);
}

TEST_CASE("hnsw remove: deleted ids never come back, counts are right") {
  auto data = random_vectors(600, 6);
  HnswIndex h(kDim, Metric::L2, {.m = 8, .ef_construction = 60, .seed = 1});
  for (std::size_t i = 0; i < 600; ++i) h.add(i, data[i]);
  std::unordered_set<std::uint64_t> gone;
  for (std::size_t i = 0; i < 600; i += 2) {
    REQUIRE(h.remove(i));
    gone.insert(i);
  }
  CHECK_FALSE(h.remove(0));
  CHECK_FALSE(h.remove(100000));
  CHECK(h.size() == 300);
  CHECK(h.deleted_count() == 300);
  for (std::size_t i = 0; i < 600; i += 7) {
    // Query exactly at a deleted vector: it must not be returned even at distance 0.
    auto r = h.search(data[i], 10, 100);
    CHECK(r.size() == 10);
    for (auto& n : r) CHECK(gone.count(n.id) == 0);
  }
}

TEST_CASE("hnsw: remove the entry point and everything else, then rebuild") {
  auto data = random_vectors(80, 7);
  HnswIndex h(kDim, Metric::L2, {.m = 4, .ef_construction = 20, .seed = 3});
  for (std::size_t i = 0; i < 80; ++i) h.add(i, data[i]);
  // Delete in order of descending distance from a query so the entry node goes early.
  for (std::size_t i = 0; i < 80; ++i) REQUIRE(h.remove(i));
  CHECK(h.size() == 0);
  CHECK(h.search(data[0], 5, 50).empty());
  CHECK(h.search(data[0], 5, 50, [](std::uint64_t) { return true; }).empty());
  // Ids can be reused; the dead graph still routes the new ones.
  for (std::size_t i = 0; i < 80; ++i) h.add(i, data[(i + 1) % 80]);
  CHECK(h.size() == 80);
  auto r = h.search(data[5], 1, 80);
  REQUIRE(r.size() == 1);
  CHECK(r[0].id == 4);  // id 4 now holds data[5]
  CHECK(r[0].distance == 0.f);
  HnswIndex c = h.compacted();
  CHECK(c.size() == 80);
  CHECK(c.deleted_count() == 0);
}

TEST_CASE("hnsw filtered search returns only accepted ids and finds most true neighbours") {
  auto data = random_vectors(2000, 8);
  FlatIndex flat(kDim, Metric::L2);
  HnswIndex h(kDim, Metric::L2, {.m = 12, .ef_construction = 100, .seed = 2});
  for (std::size_t i = 0; i < 2000; ++i) { flat.add(i, data[i]); h.add(i, data[i]); }
  for (std::size_t mod : {2u, 10u}) {  // 50% and 10% of the ids pass
    auto f = [mod](std::uint64_t id) { return id % mod == 0; };
    double sum = 0;
    auto queries = random_vectors(50, 9);
    for (auto& q : queries) {
      auto got = h.search(q, 10, 100, f);
      for (auto& n : got) CHECK(n.id % mod == 0);
      sum += recall(flat.search(q, 10, f), got);
    }
    INFO("1 in " << mod << " ids passes");
    CHECK(sum / 50 >= 0.9);
  }
  // Nothing passes: empty, and terminates.
  CHECK(h.search(data[0], 5, 50, [](std::uint64_t) { return false; }).empty());
  // One id passes, far from the query (this goes to the exact-scan fallback, not the graph).
  auto r = h.search(data[0], 5, 50, [](std::uint64_t id) { return id == 1999; });
  REQUIRE(r.size() == 1);
  CHECK(r[0].id == 1999);
}

TEST_CASE("hnsw recall with tombstones, and after compaction") {
  auto data = random_vectors(2000, 10);
  HnswIndex h(kDim, Metric::L2, {.m = 12, .ef_construction = 100, .seed = 4});
  for (std::size_t i = 0; i < 2000; ++i) h.add(i, data[i]);
  FlatIndex live(kDim, Metric::L2);
  std::mt19937 g(11);
  for (std::size_t i = 0; i < 2000; ++i) {
    if (g() % 10 < 3) h.remove(i); else live.add(i, data[i]);  // ~30% deleted
  }
  REQUIRE(h.deleted_count() > 400);
  auto c = h.compacted();
  CHECK(c.size() == live.size());
  CHECK(c.deleted_count() == 0);
  double with_tombstones = 0, compacted = 0;
  auto queries = random_vectors(60, 12);
  for (auto& q : queries) {
    auto truth = live.search(q, 10);
    with_tombstones += recall(truth, h.search(q, 10, 100));
    compacted += recall(truth, c.search(q, 10, 100));
  }
  CHECK(with_tombstones / 60 >= 0.9);
  CHECK(compacted / 60 >= 0.9);
}

TEST_CASE("hnsw with tombstones round trips; a file without deletes stays version 1") {
  auto data = random_vectors(300, 13);
  TempFile t("hnsw");
  HnswIndex h(kDim, Metric::L2, {.m = 6, .ef_construction = 40, .seed = 5});
  for (std::size_t i = 0; i < 300; ++i) h.add(i, data[i]);
  h.save(t.path);
  CHECK(slurp(t.path)[8] == 1);

  for (std::size_t i = 0; i < 300; i += 4) h.remove(i);
  h.add(0, data[1]);  // a deleted id comes back: the file holds id 0 twice, once deleted
  h.save(t.path);
  CHECK(slurp(t.path)[8] == 2);
  auto loaded = HnswIndex::load(t.path);
  CHECK(loaded.size() == h.size());
  CHECK(loaded.deleted_count() == h.deleted_count());
  for (auto& q : random_vectors(20, 14)) CHECK(same(loaded.search(q, 10, 80), h.search(q, 10, 80)));
  CHECK_FALSE(loaded.remove(4));  // was deleted before saving
  CHECK(loaded.remove(8) == false);
  CHECK(loaded.remove(5));
  // Future inserts after a load continue exactly as without a save.
  for (std::size_t i = 300; i < 330; ++i) { h.add(i, data[i - 300]); loaded.add(i, data[i - 300]); }
  h.remove(5);
  for (auto& q : random_vectors(20, 15)) CHECK(same(loaded.search(q, 10, 80), h.search(q, 10, 80)));
}

TEST_CASE("damaged deleted-entries sections are rejected, even with valid checksums") {
  TempFile t("damage");
  HnswIndex h(kDim, Metric::L2, {.m = 4, .ef_construction = 20, .seed = 6});
  auto data = random_vectors(13, 16);  // 13 nodes: 2 bitmap bytes, 3 padding bits
  for (std::size_t i = 0; i < 13; ++i) h.add(i, data[i]);
  h.remove(2);
  h.save(t.path);
  const auto good = slurp(t.path);
  REQUIRE(HnswIndex::load(t.path).deleted_count() == 1);

  auto bad = good;  // a padding bit set
  bad.back() = static_cast<unsigned char>(bad.back() | 0x80);
  fix_checksums(bad);
  spit(t.path, bad);
  CHECK_THROWS_WITH(HnswIndex::load(t.path), Catch::Matchers::ContainsSubstring("padding"));

  bad = good;  // bitmap one byte too long (also fixes the file size field)
  bad.push_back(0);
  std::uint64_t size = bad.size(), dlen = 3;
  std::memcpy(&bad[128], &size, 8);
  std::memcpy(&bad[152], &dlen, 8);
  fix_checksums(bad);
  spit(t.path, bad);
  CHECK_THROWS_AS(HnswIndex::load(t.path), FormatError);

  bad = good;  // version 1 may not carry a deleted section
  bad[8] = 1;
  fix_checksums(bad);
  spit(t.path, bad);
  CHECK_THROWS_AS(HnswIndex::load(t.path), FormatError);

  bad = good;  // a flat file may not either
  bad[12] = 1;
  fix_checksums(bad);
  spit(t.path, bad);
  CHECK_THROWS_AS(FlatIndex::load(t.path), FormatError);

  bad = good;  // two live nodes with the same id
  std::uint64_t one = 1;
  std::memcpy(&bad[format::kHeaderSize + 8 * 3], &one, 8);  // node 3 gets id 1
  fix_checksums(bad);
  spit(t.path, bad);
  CHECK_THROWS_WITH(HnswIndex::load(t.path), Catch::Matchers::ContainsSubstring("duplicate"));
}

TEST_CASE("fuzz: tombstoned files with valid checksums load cleanly or throw FormatError") {
  TempFile t("fuzz");
  HnswIndex h(kDim, Metric::L2, {.m = 4, .ef_construction = 20, .seed = 6});
  auto data = random_vectors(40, 17);
  for (std::size_t i = 0; i < 40; ++i) h.add(i, data[i]);
  for (std::size_t i = 0; i < 40; i += 3) h.remove(i);
  h.save(t.path);
  const auto good = slurp(t.path);
  std::mt19937 g(18);
  for (int round = 0; round < 300; ++round) {
    auto b = good;
    // Mutate the header's deleted-section fields and the bitmap itself.
    for (int k = 0; k < 3; ++k) {
      std::size_t pos = g() % 2 ? 144 + g() % 16 : b.size() - 1 - g() % 5;
      b[pos] = static_cast<unsigned char>(g());
    }
    fix_checksums(b);
    spit(t.path, b);
    try {
      auto x = HnswIndex::load(t.path);
      (void)x.search(data[0], 5, 30);  // must be safe to use
    } catch (const FormatError&) {
    }
  }
}

TEST_CASE("remove while searching: no crash, no deleted id after remove returns") {
  auto data = random_vectors(500, 19);
  HnswIndex h(kDim, Metric::L2, {.m = 8, .ef_construction = 50, .seed = 7});
  for (std::size_t i = 0; i < 500; ++i) h.add(i, data[i]);
  std::atomic<bool> stop{false};
  std::atomic<std::size_t> removed_below{0};  // every id < this has been removed
  std::vector<std::thread> readers;
  std::atomic<int> violations{0};
  for (int t = 0; t < 3; ++t)
    readers.emplace_back([&, t] {
      std::mt19937 g(static_cast<unsigned>(t));
      while (!stop) {
        const std::size_t floor_id = removed_below.load();
        auto r = h.search(data[g() % 500], 10, 50);
        // Ids removed before this search began (below `floor_id`) must not be in the result.
        for (auto& n : r) if (n.id < floor_id) ++violations;
      }
    });
  for (std::size_t i = 0; i < 400; ++i) {
    REQUIRE(h.remove(i));
    removed_below = i + 1;
  }
  stop = true;
  for (auto& th : readers) th.join();
  CHECK(violations == 0);
  CHECK(h.size() == 100);
}

TEST_CASE("hnsw: a selective filter is answered exactly, with deleted vectors skipped") {
  auto data = random_vectors(3000, 20);
  FlatIndex flat(kDim, Metric::L2);
  HnswIndex h(kDim, Metric::L2, {.m = 8, .ef_construction = 60, .seed = 8});
  for (std::size_t i = 0; i < 3000; ++i) { flat.add(i, data[i]); h.add(i, data[i]); }
  for (std::size_t i = 0; i < 3000; i += 5) { h.remove(i); flat.remove(i); }
  auto rare = [](std::uint64_t id) { return id % 50 == 1; };  // 2% pass, none of them deleted
  auto mixed = [](std::uint64_t id) { return id % 20 < 3; };  // 15% pass, a third of those deleted
  for (auto& q : random_vectors(20, 21)) {
    CHECK(same(h.search(q, 10, 20, rare), flat.search(q, 10, rare)));
    CHECK(same(h.search(q, 10, 20, mixed), flat.search(q, 10, mixed)));
  }
  // Fewer accepted than k: all of them, nearest first.
  auto few = h.search(data[1], 10, 20, [](std::uint64_t id) { return id == 1 || id == 2 || id == 3; });
  CHECK(few.size() == 3);
  CHECK(few[0].id == 1);
}

TEST_CASE("files written before the deleted section existed still load") {
  TempFile t("v1");
  HnswIndex h(kDim, Metric::L2, {.m = 4, .ef_construction = 20, .seed = 6});
  auto data = random_vectors(20, 22);
  for (std::size_t i = 0; i < 20; ++i) h.add(i, data[i]);
  h.save(t.path);
  auto b = slurp(t.path);
  for (std::size_t i = 144; i < 160; ++i) CHECK(b[i] == 0);  // what an older build wrote there
  CHECK(HnswIndex::load(t.path).size() == 20);
  auto bad = b;  // nonzero offset with no section
  bad[144] = 1;
  fix_checksums(bad);
  spit(t.path, bad);
  CHECK_THROWS_AS(HnswIndex::load(t.path), FormatError);
}
