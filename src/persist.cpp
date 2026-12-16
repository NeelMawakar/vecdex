#include "persist.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdio>

namespace vecdex {

static_assert(std::endian::native == std::endian::little,
              "the file format is little-endian and is written without byte swapping");

std::uint32_t crc32(const void* data, std::size_t n, std::uint32_t crc) noexcept {
  static const auto table = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  auto* p = static_cast<const unsigned char*>(data);
  crc = ~crc;
  for (std::size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
  return ~crc;
}

MappedFile::MappedFile(const char* path) {
  int fd = ::open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw IoError(std::string("cannot open ") + path + ": " + std::strerror(errno));
  struct stat st;
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    throw IoError(std::string(path) + " is not a regular file");
  }
  size_ = static_cast<std::size_t>(st.st_size);
  if (size_ == 0) {  // mmap rejects length 0; an empty file is simply not a valid index
    ::close(fd);
    return;
  }
  void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) throw IoError(std::string("cannot map ") + path + ": " + std::strerror(errno));
  data_ = static_cast<const unsigned char*>(p);
}

MappedFile::~MappedFile() {
  if (data_) ::munmap(const_cast<unsigned char*>(data_), size_);
}

void VectorStore::materialize() {
  if (!mapped_) return;
  owned_.assign(mapped_, mapped_ + mapped_n_);
  mapped_ = nullptr;
  mapped_n_ = 0;
  file_.reset();
}
void VectorStore::append(std::span<const float> v) {
  materialize();
  owned_.insert(owned_.end(), v.begin(), v.end());
}
void VectorStore::overwrite(std::size_t at, std::span<const float> v) {
  materialize();
  std::copy(v.begin(), v.end(), owned_.begin() + static_cast<std::ptrdiff_t>(at));
}
void VectorStore::resize(std::size_t n) {
  materialize();
  owned_.resize(n);
}

namespace persist {
namespace {

template <class T> void put(unsigned char* h, std::size_t off, T v) { std::memcpy(h + off, &v, sizeof v); }
template <class T> T get(const unsigned char* h, std::size_t off) {
  T v;
  std::memcpy(&v, h + off, sizeof v);
  return v;
}

void encode(const Header& h, unsigned char* b) {
  std::memset(b, 0, format::kHeaderSize);
  std::memcpy(b, kMagic, 8);
  put(b, 8, h.version); put(b, 12, h.kind); put(b, 16, h.metric); put(b, 20, h.dim);
  put(b, 24, h.count); put(b, 32, h.m); put(b, 36, h.ef_construction); put(b, 40, h.seed);
  put(b, 48, h.max_level); put(b, 52, h.entry);
  put(b, 56, h.ids_off); put(b, 64, h.ids_len); put(b, 72, h.vec_off); put(b, 80, h.vec_len);
  put(b, 88, h.links_off); put(b, 96, h.links_len); put(b, 104, h.rng_off); put(b, 112, h.rng_len);
  put(b, 144, h.del_off); put(b, 152, h.del_len);
  put(b, format::kPayloadCrcOffset, h.payload_crc);
  put(b, 128, h.file_size);
  put(b, format::kHeaderCrcOffset, std::uint32_t{0});
  put(b, format::kHeaderCrcOffset, crc32(b, format::kHeaderSize));
}

[[noreturn]] void io_fail(const std::string& what) {
  throw IoError(what + ": " + std::strerror(errno));
}

}  // namespace

void layout(Header& h) {
  h.ids_off = format::kHeaderSize;
  h.ids_len = h.count * 8;
  h.vec_off = align64(h.ids_off + h.ids_len);
  h.vec_len = h.count * h.dim * 4;
  h.links_off = h.vec_off + h.vec_len;
  h.rng_off = h.links_off + h.links_len;
  // Without a deleted section the offset is 0, which is what version 1 files always had.
  h.del_off = h.del_len ? h.rng_off + h.rng_len : 0;
  h.file_size = h.rng_off + h.rng_len + h.del_len;
}

void write_file(const std::string& path, Header h, const std::uint64_t* ids, const float* vecs,
                const std::vector<unsigned char>& links, const std::string& rng,
                const std::vector<unsigned char>& deleted) {
  h.version = deleted.empty() ? format::kVersion : format::kVersionDeleted;
  h.links_len = links.size();
  h.rng_len = rng.size();
  h.del_len = deleted.size();
  layout(h);
  // A unique temporary name in the same directory (so rename is atomic), so that two
  // concurrent saves to one path cannot interleave their bytes.
  std::string tmp = path + ".XXXXXX";
  const int fd = ::mkstemp(tmp.data());
  if (fd < 0) io_fail("cannot create a temporary file for " + path);
  std::FILE* f = ::fdopen(fd, "wb");
  if (!f) {
    const int e = errno;
    ::close(fd);
    ::unlink(tmp.c_str());
    errno = e;
    io_fail("cannot open " + tmp);
  }
  bool ok = true;
  std::uint32_t crc = 0;
  std::uint64_t pos = format::kHeaderSize;
  unsigned char hdr[format::kHeaderSize] = {};
  ok &= std::fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr;  // placeholder, rewritten below
  auto emit = [&](const void* p, std::size_t n) {
    if (n == 0) return;
    ok = ok && std::fwrite(p, 1, n, f) == n;
    crc = crc32(p, n, crc);
    pos += n;
  };
  emit(ids, h.ids_len);
  const unsigned char zeros[64] = {};
  emit(zeros, h.vec_off - pos);
  emit(vecs, h.vec_len);
  emit(links.data(), links.size());
  emit(rng.data(), rng.size());
  emit(deleted.data(), deleted.size());
  h.payload_crc = crc;
  encode(h, hdr);
  ok = ok && std::fseek(f, 0, SEEK_SET) == 0 && std::fwrite(hdr, 1, sizeof hdr, f) == sizeof hdr;
  ok = ok && std::fflush(f) == 0 && ::fsync(::fileno(f)) == 0;
  int err = ok ? 0 : errno;
  if (std::fclose(f) != 0 && ok) { ok = false; err = errno; }
  if (ok && ::rename(tmp.c_str(), path.c_str()) != 0) { ok = false; err = errno; }
  if (!ok) {
    ::unlink(tmp.c_str());
    errno = err;
    io_fail("cannot write " + path);
  }
  // Make the rename itself durable. Best effort: a failure here does not undo the save.
  const auto slash = path.find_last_of('/');
  const std::string dir = slash == std::string::npos ? "." : (slash == 0 ? "/" : path.substr(0, slash));
  if (int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC); dfd >= 0) {
    (void)::fsync(dfd);
    ::close(dfd);
  }
}

Header parse_and_verify(const MappedFile& f) {
  const unsigned char* b = f.data();
  const std::uint64_t size = f.size();
  if (size < format::kHeaderSize) throw FormatError("file is too short to be a vecdex index");
  if (std::memcmp(b, kMagic, 8) != 0) throw FormatError("not a vecdex file (bad magic)");
  Header h;
  h.version = get<std::uint32_t>(b, 8);
  if (h.version != format::kVersion && h.version != format::kVersionDeleted)
    throw FormatError("unsupported format version " + std::to_string(h.version) +
                      " (this build reads versions 1 and 2)");
  unsigned char copy[format::kHeaderSize];
  std::memcpy(copy, b, sizeof copy);
  const auto stored = get<std::uint32_t>(copy, format::kHeaderCrcOffset);
  put(copy, format::kHeaderCrcOffset, std::uint32_t{0});
  if (crc32(copy, sizeof copy) != stored) throw FormatError("header checksum mismatch");

  h.kind = get<std::uint32_t>(b, 12); h.metric = get<std::uint32_t>(b, 16); h.dim = get<std::uint32_t>(b, 20);
  h.count = get<std::uint64_t>(b, 24); h.m = get<std::uint32_t>(b, 32);
  h.ef_construction = get<std::uint32_t>(b, 36); h.seed = get<std::uint64_t>(b, 40);
  h.max_level = get<std::int32_t>(b, 48); h.entry = get<std::uint32_t>(b, 52);
  h.ids_off = get<std::uint64_t>(b, 56); h.ids_len = get<std::uint64_t>(b, 64);
  h.vec_off = get<std::uint64_t>(b, 72); h.vec_len = get<std::uint64_t>(b, 80);
  h.links_off = get<std::uint64_t>(b, 88); h.links_len = get<std::uint64_t>(b, 96);
  h.rng_off = get<std::uint64_t>(b, 104); h.rng_len = get<std::uint64_t>(b, 112);
  h.del_off = get<std::uint64_t>(b, 144); h.del_len = get<std::uint64_t>(b, 152);
  h.payload_crc = get<std::uint32_t>(b, format::kPayloadCrcOffset);
  h.file_size = get<std::uint64_t>(b, 128);

  if (h.file_size != size)
    throw FormatError(size < h.file_size ? "file is truncated" : "file has trailing bytes");
  if (h.kind != kFlat && h.kind != kHnsw) throw FormatError("unknown index kind");
  if (h.metric > 2) throw FormatError("unknown metric");
  if (h.dim == 0) throw FormatError("dimension is zero");
  // The section sizes are redundant with count and dim; they must agree exactly, and
  // each must fit in the file before anything is allocated from them.
  if (h.count > size / 8) throw FormatError("count is larger than the file");
  std::uint64_t cd;
  if (__builtin_mul_overflow(h.count, std::uint64_t{h.dim}, &cd) || cd > size / 4)
    throw FormatError("count * dim is larger than the file");
  // layout() adds these lengths in u64; bound each by the file size first so no sum wraps.
  if (h.links_off > size || h.links_len > size || h.rng_off > size || h.rng_len > size ||
      h.del_off > size || h.del_len > size)
    throw FormatError("section lies outside the file");
  if (h.kind == kFlat && (h.links_len != 0 || h.rng_len != 0))
    throw FormatError("flat index file has extra sections");
  // The deleted bitmap exists exactly in version 2 files of HNSW indexes: one bit per node.
  if (h.kind == kFlat && h.del_len != 0) throw FormatError("flat index file has extra sections");
  if (h.version == format::kVersion ? h.del_len != 0
                                    : (h.count == 0 || h.del_len != (h.count + 7) / 8))
    throw FormatError("deleted-entries section does not match the version or count");
  Header e = h;
  layout(e);
  if (e.ids_off != h.ids_off || e.ids_len != h.ids_len || e.vec_off != h.vec_off ||
      e.vec_len != h.vec_len || e.links_off != h.links_off || e.rng_off != h.rng_off || e.del_off != h.del_off ||
      e.file_size != h.file_size)
    throw FormatError("section layout is inconsistent");
  if (crc32(b + format::kHeaderSize, size - format::kHeaderSize) != h.payload_crc)
    throw FormatError("payload checksum mismatch");
  return h;
}

}  // namespace persist
}  // namespace vecdex
