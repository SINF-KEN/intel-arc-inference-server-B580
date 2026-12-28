#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/parallel_for.h"
#include "l0/cmdlist.h"
#include "loader/qwen4exp_ple.h"

// The Level Zero half of the PLE table (loader/qwen4exp_ple.h): pinning the int8 file into 32 host-USM ranges
// (q and scales per head), the tag-and-readback alias check, the sampled readback of the data, and the device
// pointer table. GPU only; tests/loader/qwen4exp_load_checkpoint_test.cc runs it.
namespace loader {
namespace {

// Rows of a head compared with the file after the copy: the first, the last and every 4096th, each read by its own
// pread, 16 in flight (one at a time, ~156k random reads of a few bytes took 95 s of disk latency).
size_t compare_rows(const Q4PleHost& h, uint32_t head, const int8_t* q, const uint8_t* s) {   // q null: scales only
  const uint64_t n = h.rows(head);
  const size_t sb = q4_ple_scale_bytes(h.scale());
  std::vector<uint64_t> rows;
  for (uint64_t r = 0; r < n; r += 4096) rows.push_back(r);
  if (n > 0 && rows.back() != n - 1) rows.push_back(n - 1);
  common::parallel_for(rows.size(), 16, [&](size_t i) {
    const uint64_t r = rows[i];
    std::vector<int8_t> fq(h.dim());
    std::vector<uint8_t> fs(sb);
    h.read_row(head, r, fq.data(), fs.data());
    if ((q && std::memcmp(q + r * h.dim(), fq.data(), h.dim()) != 0) || std::memcmp(s + r * sb, fs.data(), sb) != 0)
      throw std::runtime_error("q4_ple_fill: head " + std::to_string(head) + " row " + std::to_string(r) +
                               " reads back different from the file after the copy into host USM");
  });
  const size_t checked = rows.size();
  return checked;
}

// Reads in flight while the table is read from the disk.
constexpr unsigned kQ4PleReaders = 4;

}  // namespace

Q4PleTable q4_ple_alloc(l0::Context& ctx, const model::Qwen4ExpDesc& d, const Q4PleHost& h, bool ssd) {
  const auto t0 = std::chrono::steady_clock::now();
  check_q4_ple(d, h);
  Q4PleTable t;
  t.scale = h.scale();
  t.bytes = ssd ? h.scale_bytes() : h.bytes();
  t.mem_before = q4_mem_available();
  check_q4_ple_host_fit(t.bytes, t.mem_before);
  const uint32_t H = h.heads();
  // Plain Host, not HostLocked, as the expert mirrors: locking waits for the two-card startup fix.
  for (uint32_t i = 0; i < H; ++i) {
    if (!ssd) t.q.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, h.q_bytes(i), kQ4PlePage));
    t.s.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, h.s_bytes(i), kQ4PlePage));
  }
  // The device pointer table: q[0..H), s[0..H) as u64 - what q4_ple_gather indexes by head.
  std::vector<uint64_t> ptrs(2 * H);
  for (uint32_t i = 0; i < H; ++i) {
    ptrs[i] = ssd ? 0 : reinterpret_cast<uint64_t>(t.q[i]->ptr());
    ptrs[H + i] = reinterpret_cast<uint64_t>(t.s[i]->ptr());
  }
  t.ptrs = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, ptrs.size() * 8);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(t.ptrs->ptr(), ptrs.data(), ptrs.size() * 8);
  t.alloc_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  t.seconds = t.alloc_seconds;
  return t;
}

void q4_ple_fill(Q4PleTable& t, const Q4PleHost& h) {
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t H = h.heads();
  // the ranges in the pointer table's order: q[0..H) (none under --n-gram-location ssd), then s[0..H)
  const uint32_t Q = uint32_t(t.q.size());
  const auto range = [&](uint32_t r) -> l0::Mem& { return r < Q ? *t.q[r] : *t.s[r - Q]; };
  size_t checked_rows = 0;
  t.check_skipped = Q && q4_ple_checked(h, &checked_rows);   // ssd compares scales only: never recorded
  // 1. A tag at the start of every 2 MiB page of every range, then every tag read back: an allocation that aliased
  //    another's pages shows the later range's tag.
  for (uint32_t r = 0; r < Q + H; ++r) {
    l0::Mem& m = range(r);
    for (uint64_t p = 0; p * kQ4PlePage + 8 <= m.size(); ++p) {
      const uint64_t tag = q4_ple_tag(r, p);
      std::memcpy(static_cast<uint8_t*>(m.ptr()) + p * kQ4PlePage, &tag, 8);
    }
  }
  for (uint32_t r = 0; r < Q + H; ++r) {
    l0::Mem& m = range(r);
    for (uint64_t p = 0; p * kQ4PlePage + 8 <= m.size(); ++p) {
      uint64_t got = 0;
      std::memcpy(&got, static_cast<const uint8_t*>(m.ptr()) + p * kQ4PlePage, 8);
      if (got != q4_ple_tag(r, p))
        throw std::runtime_error("q4_ple_fill: host range " + std::to_string(r) + " page " + std::to_string(p) +
                                 " reads back another tag - two pinned allocations alias");
      t.tag_checksum += got;
    }
  }
  t.tag_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  // 2. The data, head by head, read from the disk into the ranges; sampled rows compared with the file (once per
  //    table file: q4_ple_checked).
  for (uint32_t i = 0; i < H; ++i) {
    const auto c0 = std::chrono::steady_clock::now();
    h.read(i, Q ? t.q[i]->ptr() : nullptr, t.s[i]->ptr(), kQ4PleReaders);
    t.copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
    if (!t.check_skipped)
      t.rows_checked += compare_rows(h, i, Q ? t.q[i]->as<int8_t>() : nullptr, t.s[i]->as<uint8_t>());
  }
  if (Q && !t.check_skipped) q4_ple_mark_checked(h, t.rows_checked);
  if (t.check_skipped) t.rows_checked = checked_rows;
  // Each page's first word recorded (the engine reads them back through the pointer table).
  for (uint32_t r = 0; r < Q + H; ++r) {
    l0::Mem& m = range(r);
    for (uint64_t p = 0; p * kQ4PlePage + 8 <= m.size(); ++p) {
      uint64_t w = 0;
      std::memcpy(&w, static_cast<const uint8_t*>(m.ptr()) + p * kQ4PlePage, 8);
      t.page_words.push_back(w);
    }
  }
  t.mem_after = q4_mem_available();
  t.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace loader
