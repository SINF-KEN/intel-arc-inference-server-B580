#pragma once
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace loader {

struct TensorInfo {
  std::string dtype;             // "BF16" | "F16" | "F32" | "I32" (as spelled by safetensors)
  std::vector<uint64_t> shape;
  uint64_t begin = 0, end = 0;   // offsets into the file's data section
  uint32_t file = 0;             // index into file_names()
};

// Read-only mmap of one file. Its page cache is dropped when it is destroyed: a load reads more of the model than the
// RAM left beside the host-memory allocations holds, and the cached shards kept free memory at the low watermark, so the
// kernel's reclaim made the GPU driver swap host-memory allocations out under the first request (they came back at
// the swap file's ~40 MB/s, a 4,511-id tp prefill took 77 s).
class MappedFile {
 public:
  explicit MappedFile(const std::string& path);
  ~MappedFile();
  MappedFile(MappedFile&& o) noexcept;
  MappedFile(const MappedFile&) = delete("owns a file mapping; move it");
  MappedFile& operator=(const MappedFile&) = delete("owns a file mapping; move it");
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }
  int fd() const { return fd_; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  int fd_ = -1;
};

// The checkpoint's sharded tensor set, manifest = the index (dedup by name).
// Bytes [begin, end) of one file of a SafetensorsSet (file offsets), for read_ahead.
struct FileRange {
  uint32_t file = 0;
  uint64_t begin = 0, end = 0;
};

class SafetensorsSet {
 public:
  explicit SafetensorsSet(const std::string& snapshot_dir);
  // `single_file_ok` also opens a directory with no index and one `model.safetensors` (every published
  // DFlash drafter ships that way): its header is the manifest. Without it - every target loader - a missing index
  // is the error it always was.
  SafetensorsSet(const std::string& snapshot_dir, bool single_file_ok);
  // A file every tensor of which the index maps to names `skip` holds for is never opened (it may be missing): its
  // tensors are left out of tensors(). Tensors `skip` holds for in other files stay in.
  SafetensorsSet(const std::string& snapshot_dir, std::function_ref<bool(const std::string&)> skip);
  const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }
  const uint8_t* data(const TensorInfo& t) const;
  size_t bytes(const TensorInfo& t) const { return t.end - t.begin; }
  const std::vector<std::string>& file_names() const { return names_; }
  // The bytes `ts` occupy, sorted by file and offset, touching ranges merged.
  std::vector<FileRange> ranges(const std::vector<const TensorInfo*>& ts) const;
  // Reads `r` into the page cache - `readers` threads, 8 MiB preads - and returns the bytes read. A loader that walks
  // the checkpoint tensor by tensor then faults on cached pages instead of waiting on the disk a page fault at a time
  // (MADV_SEQUENTIAL's readahead alone read a Flash-Next checkpoint at ~0.3 GB/s from a disk that reads 1.1 GB/s).
  size_t read_ahead(const std::vector<FileRange>& r, unsigned readers) const;
  // Copies tensor `t`'s bytes to `dst` straight from the disk (O_DIRECT, 8 MiB aligned reads through a bounce buffer
  // a reader; buffered preads where the file system refuses O_DIRECT) on `readers` threads: no page cache is filled
  // and no copy of the mapping faulted in a page at a time.
  void read_into(const TensorInfo& t, void* dst, unsigned readers) const;
  // Reads `r` straight from the disk into the mapping: each range's whole pages are replaced by anonymous memory that
  // O_DIRECT reads fill (`readers` threads, 8 MiB reads: 1.4-1.5 GB/s from the box's disk against 0.9-1.1 for buffered
  // preads), its partial end pages go through the page cache. The mapping shows the file's
  // bytes either way; a range's whole pages read as zeros only until this returns, so nothing may read them meanwhile.
  // Where the file system refuses O_DIRECT, read_ahead's buffered reads. Returns the bytes read.
  size_t read_mapped(const std::vector<FileRange>& r, unsigned readers) const;
  // Maps the files back over read_mapped's whole pages of `r`, freeing their memory.
  void release_mapped(const std::vector<FileRange>& r) const;
  // Bytes [off, off + n) of tensor `t` by one pread, the file read as random access (no read-ahead around them).
  void read_bytes(const TensorInfo& t, uint64_t off, size_t n, void* dst) const;
  // Tensor `t`'s first byte as an offset into its file (the header included), and that file's path.
  uint64_t file_offset(const TensorInfo& t) const { return data_start_[t.file] + t.begin; }
  std::string file_path(const TensorInfo& t) const { return dir_ + names_[t.file]; }
  // Advise the kernel to drop page-cache pages faulted in through the shard mappings
  // (e.g. after uploading lm_head / small tensors) so they do not force anonymous RAM into zram.
  void drop_page_cache() const;

  // Parses one safetensors header (8-byte LE length + JSON). Exposed for tests.
  static std::vector<std::pair<std::string, TensorInfo>> parse_header(const uint8_t* p, size_t n);

 private:
  SafetensorsSet(const std::string& snapshot_dir, bool single_file_ok,
                 std::optional<std::function_ref<bool(const std::string&)>> skip);
  std::vector<MappedFile> files_;
  std::vector<size_t> data_start_;   // per file: 8 + header_len
  std::vector<std::string> names_;
  std::string dir_;   // the snapshot directory the names are relative to
  std::map<std::string, TensorInfo> tensors_;
};

// The checkpoint read one layer ahead of the repack: layer l + 1's tensors (`prefix` + "layers.<l>.") are read from
// the disk into the mapping (SafetensorsSet::read_mapped, kReaders O_DIRECT readers) while layer l is repacked, and
// layer l - 1's memory is given back to the file once layer l's read is in. Before it Flash-Next's repack read the
// mappings a page fault at a time (0.3 GB/s), then through the page cache with buffered preads (0.5-0.9 GB/s beside
// the PLE table's reads). Nothing may read layer l's tensors before before(l) returns.
class LayerReadAhead {
 public:
  static constexpr unsigned kReaders = 4;
  LayerReadAhead(const SafetensorsSet& set, const std::string& prefix, uint32_t layers);
  ~LayerReadAhead();
  // Before layer l's repack (layer l - 1's is done): waits for its read (started here when it was not), gives layer
  // l - 1's memory back, then starts layer l + 1's.
  void before(uint32_t l);
  double waited() const { return waited_; }
  std::string line() const;

 private:
  void start(uint32_t l);
  const SafetensorsSet& set_;
  std::vector<std::vector<const TensorInfo*>> by_;
  std::vector<std::vector<FileRange>> read_;   // per layer: the ranges read_mapped holds until the release
  std::future<size_t> ahead_;
  uint32_t next_ = 0;
  size_t bytes_ = 0;
  double read_s_ = 0, waited_ = 0;
};

}  // namespace loader
