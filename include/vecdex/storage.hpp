#pragma once
// Shared pieces of the on-disk format and of memory-mapped vector storage.
// The format is described in docs/FORMAT.md.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace vecdex {

// Thrown by load() when a file is not a valid vecdex file: wrong magic, unsupported
// version, truncated, checksum mismatch, or internally inconsistent.
struct FormatError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Thrown by save()/load() when the operating system refuses (missing file, no space, ...).
struct IoError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

namespace format {
inline constexpr std::size_t kHeaderSize = 192;
inline constexpr std::uint32_t kVersion = 1;         // no deleted entries
inline constexpr std::uint32_t kVersionDeleted = 2;  // adds the deleted-entries bitmap
inline constexpr std::size_t kPayloadCrcOffset = 120;  // u32, over bytes [kHeaderSize, file_size)
inline constexpr std::size_t kHeaderCrcOffset = 136;   // u32, over the header with these 4 bytes zeroed
}  // namespace format

// CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320). Pass the previous result as
// `crc` to continue over more bytes.
std::uint32_t crc32(const void* data, std::size_t n, std::uint32_t crc = 0) noexcept;

// A read-only memory-mapped file. Created by load(); kept alive by the index that uses it.
// Replacing the file with save() (write to a temporary, then rename) is safe while it is
// mapped. Truncating or overwriting it in place from another process is not: reads of
// pages past the new end raise SIGBUS.
class MappedFile {
 public:
  explicit MappedFile(const char* path);  // throws IoError
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  const unsigned char* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }

 private:
  const unsigned char* data_ = nullptr;
  std::size_t size_ = 0;
};

// Locks shared by an index and its moves. `writer` serialises add() and save(); `rw`
// protects the data that search() reads: searches take it shared, and a writer takes it
// exclusively only for the short step that publishes a new element.
// glibc's reader-writer lock prefers readers, so a steady stream of searches can starve a
// writer forever (seen in these tests: they never finished). This wrapper adds a gate: a
// writer holds the gate while it waits for current readers to leave, and new readers queue
// behind it. Works with std::shared_lock and std::unique_lock.
class FairSharedMutex {
 public:
  void lock_shared() {
    std::lock_guard<std::mutex> g(gate_);  // waits while a writer is queued
    rw_.lock_shared();
  }
  void unlock_shared() { rw_.unlock_shared(); }
  void lock() {
    std::lock_guard<std::mutex> g(gate_);  // blocks new readers until we hold rw_
    rw_.lock();
  }
  void unlock() { rw_.unlock(); }

 private:
  std::mutex gate_;
  std::shared_mutex rw_;
};

struct Sync {
  FairSharedMutex rw;
  std::mutex writer;
};

// Row-major float storage that either owns its memory or points into a MappedFile.
// Appending to a mapped store first copies it into owned memory (copy on write).
class VectorStore {
 public:
  VectorStore() = default;
  VectorStore(std::shared_ptr<const MappedFile> file, const float* data, std::size_t n)
      : file_(std::move(file)), mapped_(data), mapped_n_(n) {}
  const float* data() const noexcept { return mapped_ ? mapped_ : owned_.data(); }
  std::size_t size() const noexcept { return mapped_ ? mapped_n_ : owned_.size(); }
  bool is_mapped() const noexcept { return mapped_ != nullptr; }
  void append(std::span<const float> v);
  void resize(std::size_t n);  // shrink only (used to undo an append)
  // Overwrites floats [at, at + v.size()) (materializes a mapped store first).
  void overwrite(std::size_t at, std::span<const float> v);

  void materialize();  // copy a mapped store into owned memory; invalidates data()

 private:
  std::vector<float> owned_;
  std::shared_ptr<const MappedFile> file_;
  const float* mapped_ = nullptr;
  std::size_t mapped_n_ = 0;
};

}  // namespace vecdex
