#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "loader/qwen4exp_ple_hash.h"   // the hash in exact integers, Q4PleScale (header-only)
#include "loader/safetensors.h"
#include "model/qwen4exp.h"

// Qwen3.8-Flash-Next's PLE n-gram table on the host - the int8 file (the quantizer repo's
// tools/quantize/qwen4exp/ple_int8.py) read by mmap, checked against the descriptor, and
// copied into 16 + 16 host-USM ranges the device reads zero-copy (q4_ple_gather
// dereferences them through the device pointer table `ptrs`, by an index it computes itself).
//
// **Why per head.** The table is 51.8 GB, more than one pinned allocation is relied on to hold; head h's rows
// [offset_h, offset_h + prime_h) are contiguous in the hash's id space, so each head is one ~3.2 GB range (+ its
// scales), the "PLE table's shards" - and the allocation, the pointer passing and the load-time checks below are the
// mechanism the expert mirror reuses.
//
// The file (one safetensors set, an index json): per head h `ple.h<h>.q` I8 [prime_h][dim] and
// `ple.h<h>.s` F32 or BF16 [prime_h] (one dtype for all heads), `ple.layer_multipliers` I64 [3],
// `ple.ngram_heads_vocab_sizes` / `ple.ngram_heads_offsets` I64 [heads]. Row r of head h dequantises to
// bf16(float(q) x float(s)) (row rule; qwen4exp_ref.PleTable's int8 reader).
namespace loader {

// The int8 file, mmapped (a SafetensorsSet over its directory). Throws naming the tensor when a head's
// q / s is missing or misshapen, the scale dtypes differ, or the I64 tensors are absent.
struct Q4PleHost {
  explicit Q4PleHost(const std::string& dir);
  Q4PleScale scale() const { return scale_; }
  uint32_t heads() const { return uint32_t(rows_.size()); }
  uint32_t dim() const { return dim_; }
  uint64_t rows(uint32_t h) const { return rows_.at(h); }
  const int8_t* q(uint32_t h) const { return q_.at(h); }
  const void* s(uint32_t h) const { return s_.at(h); }
  size_t q_bytes(uint32_t h) const { return size_t(rows(h)) * dim_; }
  size_t s_bytes(uint32_t h) const { return size_t(rows(h)) * q4_ple_scale_bytes(scale_); }
  size_t bytes() const;   // every head's q + s
  size_t scale_bytes() const;   // every head's s (--n-gram-location ssd pins only these)
  // Head h's q and s rows from the disk into `q_dst` / `s_dst` (SafetensorsSet::read_into, `readers` threads).
  void read(uint32_t h, void* q_dst, void* s_dst, unsigned readers) const;   // q_dst null: the scales only
  // Row r of head h's q and s bytes, one pread each (the load's sampled comparison).
  void read_row(uint32_t h, uint64_t r, int8_t* q_dst, void* s_dst) const;
  // Row r of head h as bf16(float(q) x float(s)) - the reference's dequant (the test's and check).
  void dequant_row(uint32_t h, uint64_t r, uint16_t* out) const;
  // Head h's q rows in the file: its path (the symlink as the snapshot names it) and the byte offset of row 0.
  std::string q_path(uint32_t h) const { return set_->file_path(qt_.at(h)); }
  uint64_t q_offset(uint32_t h) const { return set_->file_offset(qt_.at(h)); }
  std::string s_path(uint32_t h) const { return set_->file_path(st_.at(h)); }   // its scales' file
  std::array<uint64_t, 3> multipliers{};   // the file's I64 tensors
  std::vector<uint64_t> sizes, offsets;
  std::string dir;

 private:
  std::unique_ptr<SafetensorsSet> set_;
  Q4PleScale scale_ = Q4PleScale::F32;
  uint32_t dim_ = 0;
  std::vector<uint64_t> rows_;
  std::vector<const int8_t*> q_;
  std::vector<const void*> s_;
  std::vector<TensorInfo> qt_, st_;
};

// The file against the descriptor, before a byte is pinned: heads = d.ple_heads, dim = d.ple_dim, the I64
// tensors = the formula for (d.vocab, d.ngram, ple index 0, d.ple_seed) and d.ple_base, each head's rows =
// its size. Throws naming the tensor and both values.
void check_q4_ple(const model::Qwen4ExpDesc& d, const Q4PleHost& h);

// The host-memory rule: the table must fit in MemAvailable less a margin,
// q4_host_margin_bytes(): 16 GiB, or B70_HOST_MARGIN_GB (an integer 1..64, GiB; any other value throws). Throws naming
// both numbers; `mem_available` 0 = unknown (no /proc/meminfo): passes.
inline constexpr size_t kQ4PleHostMargin = size_t(16) << 30;
size_t q4_host_margin_bytes();
void check_q4_ple_host_fit(size_t table_bytes, size_t mem_available);
// Everything pinned beside the cards: the PLE table, the experts' host mirrors and an explicit
// prefix cache, together within MemAvailable less the same margin. q4_host_fits is the rule (`mem_available`
// 0 = unknown: fits); check_q4_host_fit throws naming each part, the sum and MemAvailable.
bool q4_host_fits(size_t pinned_bytes, size_t mem_available);
// The PLE table's pinned host bytes: the whole table, or under --n-gram-location ssd its scales and the reader's row cache.
size_t q4_ple_pinned_bytes(const Q4PleHost& h, bool ssd);
void check_q4_host_fit(size_t ple_bytes, size_t mirror_bytes, size_t prefix_bytes, size_t mem_available);
// The host memory the process may still take (common/host_memory.h: MemAvailable, less under a cgroup limit) in bytes; 0
// when unknown.
size_t q4_mem_available();

// "<snapshot>/ple-int8/" (shipped inside our model repo), else "<snapshot>-ple-int8/" (the snapshot path without its
// trailing slash; made once by ple_int8.py). Throws,
// naming the directory and ple_int8.py's command line, when it holds no model.safetensors.index.json.
std::string q4_ple_dir(const std::string& snapshot_dir);

// The tag the loader writes at the start of every 2 MiB page of every host range before the data lands
// (the alias check: a page two ranges share reads back the later tag), and the page size.
inline constexpr size_t kQ4PlePage = size_t(2) << 20;
inline uint64_t q4_ple_tag(uint32_t range, uint64_t page) {
  return 0x5134504C45000000ull ^ (uint64_t(range) << 40) ^ page;   // "Q4PLE" | range | page
}

// The sampled row check (q4_ple_fill's rows compared with the file after the copy) runs once per table file: after it
// passes, q4_ple_mark_checked writes a record - the engine version and each int8 file's path, size, mtime and inode -
// to <XDG_CACHE_HOME or ~/.cache>/b70/ple-checked-<hash of the directory>; a later load whose files match it
// (q4_ple_checked, `rows`: the rows that run compared) skips the check, and any change (a re-download, a new file)
// runs it again. A record that cannot be written is left out (the next load checks again).
std::string q4_ple_checked_path(const Q4PleHost& h);
bool q4_ple_checked(const Q4PleHost& h, size_t* rows = nullptr);
void q4_ple_mark_checked(const Q4PleHost& h, size_t rows);

struct Q4PleTable {                        // 16 host-USM ranges (q) + 16 (scales); device-visible
  std::vector<std::shared_ptr<l0::Mem>> q, s;   // q empty under --n-gram-location ssd (the rows stay on the drive)
  std::unique_ptr<l0::Mem> ptrs;           // device u64 [32]: q[0..15] (0 without them), s[0..15] - the kernel's table
  size_t bytes = 0;
  Q4PleScale scale = Q4PleScale::F32;
  uint64_t tag_checksum = 0;               // host-side: the sum of the tags written and read back
  // The data's first u64 of every 2 MiB page of every range, range-major (q[0..15] then s[0..15]): what
  // q4_ple_check reads through `ptrs` on the device (the loader read them back on the host).
  std::vector<uint64_t> page_words;
  size_t rows_checked = 0;                 // sampled rows compared with the file after the copy
  bool check_skipped = false;              // the rows were compared by an earlier load (q4_ple_checked): rows_checked
                                           // is that load's count
  size_t mem_before = 0, mem_after = 0;    // MemAvailable around the pinning (0: unknown)
  double seconds = 0;
  double alloc_seconds = 0, tag_seconds = 0, copy_seconds = 0;   // of `seconds`: the ranges and the pointer table
                                                                  // allocated; the page tags; the rows read
};
// The pinned table in two halves, so that the file's 52 GB are read while the layers load. q4_ple_alloc checks the
// file against the descriptor (check_q4_ple), refuses when the bytes do not fit the host (check_q4_ple_host_fit),
// allocates host USM per range (`zeMemAllocHost` through `ctx`) and the device pointer table on `ctx`'s device (Level
// Zero, the loader's thread); q4_ple_fill writes and reads back a tag per 2 MiB page (all ranges before any data),
// copies the heads' rows from the disk, compares sampled rows with the file and records each page's first word (no
// Level Zero: any thread). `h` outlives both.
// `ssd` (--n-gram-location ssd): the scale ranges only - the q rows are read from the drive at each step
// (loader/qwen4exp_ple_reader.h) - and the host fit counts them alone.
Q4PleTable q4_ple_alloc(l0::Context& ctx, const model::Qwen4ExpDesc& d, const Q4PleHost& h, bool ssd = false);
void q4_ple_fill(Q4PleTable& t, const Q4PleHost& h);

}  // namespace loader
