#pragma once
// Internal helpers shared by FlatIndex and HnswIndex save/load.
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vecdex/storage.hpp"

namespace vecdex::persist {

constexpr char kMagic[8] = {'V', 'E', 'C', 'D', 'E', 'X', 'I', 'X'};
enum Kind : std::uint32_t { kFlat = 1, kHnsw = 2 };

struct Header {
  std::uint32_t version = format::kVersion, kind = 0, metric = 0, dim = 0;
  std::uint64_t count = 0;
  std::uint32_t m = 0, ef_construction = 0;
  std::uint64_t seed = 0;
  std::int32_t max_level = -1;
  std::uint32_t entry = 0;
  std::uint64_t ids_off = 0, ids_len = 0, vec_off = 0, vec_len = 0, links_off = 0, links_len = 0,
                rng_off = 0, rng_len = 0, del_off = 0, del_len = 0, file_size = 0;
  std::uint32_t payload_crc = 0;
};

constexpr std::uint64_t align64(std::uint64_t x) { return (x + 63) & ~std::uint64_t{63}; }

// Fills in the offsets and file_size from count, dim and the section lengths that are set.
void layout(Header& h);

// Writes `path` atomically: a temporary file in the same directory, fsync, rename. The
// sections are written in order; `links` and `rng` may be empty.
// `deleted` is the bitmap of deleted nodes (bit i of byte i/8), or empty when there are none;
// a non-empty one makes the file version 2.
void write_file(const std::string& path, Header h, const std::uint64_t* ids, const float* vecs,
                const std::vector<unsigned char>& links, const std::string& rng,
                const std::vector<unsigned char>& deleted = {});

// Validates magic, version, sizes and both checksums of the mapped bytes and returns the
// header. Throws FormatError. Everything it returns has been bounds-checked against the file.
Header parse_and_verify(const MappedFile& f);

// Bounds-checked little-endian reader for the links section.
struct Cursor {
  const unsigned char* p;
  const unsigned char* end;
  std::uint32_t u32() {
    if (end - p < 4) throw FormatError("links section is truncated");
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    p += 4;
    return v;
  }
};

inline void put_u32(std::vector<unsigned char>& out, std::uint32_t v) {
  unsigned char b[4];
  std::memcpy(b, &v, 4);
  out.insert(out.end(), b, b + 4);
}

}  // namespace vecdex::persist
