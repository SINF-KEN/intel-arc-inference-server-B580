// The PLE table read from the drive on demand (loader/qwen4exp_ple_reader.h), host only.
//
//   1. a test-written int8 file in ple_int8.py's format (3 heads of ~30k rows, bf16 scales; the q tensors start off a
//      page), written beside the test (a drive: O_DIRECT, which tmpfs refuses): every row of a ticket through the
//      reader byte-equal to Q4PleHost::read_row - the first and last row of each head, every row that straddles a page
//      end, random rows - and a ticket with repeated rows; the same rows again come from the row cache (hits counted)
//      and are equal; a read delayed by the test hook still lands; a shard cut short after the host opened it is
//      refused naming it;
//   2. where the real snapshot exists (argv[1], the Hugging Face id by default; else SKIP of this part only): 4,096
//      random positions' rows (q4_ple_ids over random tokens) and every head's first and last row byte-equal to
//      read_row; the drive's rotational flag and the reader's counters printed.
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "loader/qwen4exp_ple.h"
#include "loader/qwen4exp_ple_hash.h"
#include "loader/qwen4exp_ple_reader.h"
#include "loader/snapshot.h"
#include "model/qwen4exp.h"
#include "qwen4exp_ple_file.h"

namespace {

namespace fs = std::filesystem;
using qwen4exp_ple_file::write_file;

// Every position of `ids` (heads per position) through one ticket, compared with read_row.
void check_ticket(loader::Q4PleReader& rd, const loader::Q4PleHost& h, const std::vector<uint64_t>& ids) {
  const uint32_t H = h.heads(), D = h.dim();
  const size_t n = ids.size() / H;
  std::vector<uint8_t> got(ids.size() * D, 0xA5), want(D), scale(4);
  rd.collect(rd.issue(ids.data(), n, got.data()));
  for (size_t j = 0; j < ids.size(); ++j) {
    const uint32_t hd = uint32_t(j % H);
    h.read_row(hd, ids[j] - h.offsets[hd], reinterpret_cast<int8_t*>(want.data()), scale.data());
    if (std::memcmp(got.data() + j * D, want.data(), D) != 0)
      std::fprintf(stderr, "head %u row %llu differs from read_row\n", hd, (unsigned long long)(ids[j] - h.offsets[hd]));
    CHECK(std::memcmp(got.data() + j * D, want.data(), D) == 0);
  }
}

}  // namespace

int main(int argc, char** argv) {
  // --- 1. the test-written file ----------------------------------------------------------------------------------
  const std::vector<uint64_t> p = loader::q4_ple_primes(30000, 3, 0);
  const fs::path dir = fs::current_path() / ("qwen4exp_ple_reader_test_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  write_file(dir, p);
  {
    const loader::Q4PleHost h(dir.string());
    CHECK(h.q_offset(0) % 4096 != 0);   // the data starts off a page, as the real shards'
    loader::Q4PleReader rd(h, 16, 4096);
    std::vector<uint64_t> ids;
    // first, last and every straddling row of each head; rows are padded to whole positions with head-h rows
    std::vector<std::vector<uint64_t>> rows(3);
    for (uint32_t hd = 0; hd < 3; ++hd) {
      rows[hd] = {0, p[hd] - 1};
      for (uint64_t r = 0; r < p[hd]; ++r) {
        const uint64_t at = h.q_offset(hd) + r * 160;
        if (at / 4096 != (at + 159) / 4096) rows[hd].push_back(r);
      }
    }
    size_t straddlers = 0;
    for (uint32_t hd = 0; hd < 3; ++hd) straddlers += rows[hd].size() - 2;
    CHECK(straddlers > 100);
    std::mt19937_64 rng(7);
    for (uint32_t hd = 0; hd < 3; ++hd)
      while (rows[hd].size() < 6000) rows[hd].push_back(rng() % p[hd]);
    for (size_t k = 0; k < 6000; ++k)
      for (uint32_t hd = 0; hd < 3; ++hd) ids.push_back(h.offsets[hd] + rows[hd][k % rows[hd].size()]);
    check_ticket(rd, h, ids);
    // repeated rows within a ticket
    std::vector<uint64_t> rep;
    for (int k = 0; k < 40; ++k)
      for (uint32_t hd = 0; hd < 3; ++hd) rep.push_back(h.offsets[hd] + (k % 3) * 1000 + hd);
    check_ticket(rd, h, rep);
    // the same rows again: from the row cache, equal
    rd.reset_counters();
    check_ticket(rd, h, rep);
    const loader::Q4PleReader::Counters c = rd.counters();
    CHECK_EQ(c.hits, c.rows);
    CHECK_EQ(c.reads, uint64_t(0));
    // rows warmed for a later ticket: read once, then all from the row cache
    std::vector<uint64_t> next;
    for (int k = 0; k < 40; ++k)
      for (uint32_t hd = 0; hd < 3; ++hd) next.push_back(h.offsets[hd] + 5000 + k * 7 + hd);
    rd.reset_counters();
    rd.warm(next.data(), next.size() / 3);
    // no ticket to wait on: until a warm finds them all
    for (int i = 0; i < 1000 && rd.counters().hits < next.size(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      rd.reset_counters();
      rd.warm(next.data(), next.size() / 3);
    }
    rd.reset_counters();
    check_ticket(rd, h, next);
    CHECK_EQ(rd.counters().hits, rd.counters().rows);
    // a delayed read still lands
    rd.set_read_delay_us(3000);
    std::vector<uint64_t> fresh;
    for (uint32_t hd = 0; hd < 3; ++hd) fresh.push_back(h.offsets[hd] + p[hd] / 2 + 17);
    check_ticket(rd, h, fresh);
    // tickets issued together (one wake for all): each lands, one collected inside the scope too
    {
      std::array<std::vector<uint64_t>, 5> part;
      std::array<std::vector<uint8_t>, 5> got;
      std::array<uint64_t, 5> ticket{};
      loader::Q4PleReader cold(h, 16, 4096);   // its row cache empty: every row is a read
      const auto issue = [&](size_t t) {
        for (uint64_t k = 0; k < 4; ++k)
          for (uint32_t hd = 0; hd < 3; ++hd) part[t].push_back(h.offsets[hd] + p[hd] / 3 + 501 * t + 37 * k);
        got[t].assign(part[t].size() * 160, 0xA5);
        ticket[t] = cold.issue(part[t].data(), 4, got[t].data());
      };
      {
        const loader::Q4PleReader::Together together(&cold);
        issue(0);
        issue(1);
        cold.collect(ticket[0]);
        for (size_t t = 2; t < 5; ++t) issue(t);
      }
      for (size_t t = 1; t < 5; ++t) cold.collect(ticket[t]);
      CHECK_EQ(cold.counters().hits, uint64_t(0));   // read, not cached
      std::vector<uint8_t> want(160), scale(4);
      for (size_t t = 0; t < 5; ++t)
        for (size_t j = 0; j < part[t].size(); ++j) {
          h.read_row(uint32_t(j % 3), part[t][j] - h.offsets[j % 3], reinterpret_cast<int8_t*>(want.data()), scale.data());
          CHECK(std::memcmp(got[t].data() + j * 160, want.data(), 160) == 0);
        }
    }
    std::printf("synthetic: %zu rows checked (%zu straddlers); %s\n", ids.size() + 2 * rep.size() + fresh.size(),
                straddlers, rd.line().c_str());
    // a shard cut short after the host opened it: refused naming it
    fs::resize_file(h.q_path(0), h.q_offset(0) + 1000);
    bool refused = false;
    try {
      loader::Q4PleReader cut(h, 2, 64);
    } catch (const std::exception& e) {
      refused = std::string(e.what()).find("ple_int8-00001-of-00001.safetensors") != std::string::npos;
      std::printf("cut shard refused: %s\n", e.what());
    }
    CHECK(refused);
  }
  fs::remove_all(dir);

  // --- 2. the real snapshot, sampled -------------------------------------------------------------------------------
  const std::string arg = argc > 1 ? argv[1] : "urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ";
  std::string ple;
  try {
    ple = loader::q4_ple_dir(loader::resolve_snapshot(arg));
  } catch (const std::exception& e) {
    std::printf("the real table: SKIP (%s)\n", e.what());
    std::printf("PASS\n");
    return 0;
  }
  const loader::Q4PleHost h(ple);
  std::string dev;
  const bool rot = loader::q4_ple_rotational(h.q_path(0), &dev);
  loader::Q4PleReader rd(h);
  const model::Qwen4ExpDesc& d = model::qwen4exp();
  const auto mult = loader::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed);
  std::mt19937 rng(11);
  std::vector<uint64_t> ids;
  for (uint32_t hd = 0; hd < h.heads(); ++hd) ids.push_back(h.offsets[hd]);
  for (uint32_t hd = 0; hd < h.heads(); ++hd) ids.push_back(h.offsets[hd] + h.rows(hd) - 1);
  for (int k = 0; k < 4096; ++k) {
    const auto row = loader::q4_ple_ids(rng() % d.vocab, rng() % d.vocab, rng() % d.vocab, mult, h.sizes, h.offsets);
    ids.insert(ids.end(), row.begin(), row.end());
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<uint8_t> chunk(ids.size() * h.dim());
  rd.collect(rd.issue(ids.data(), ids.size() / h.heads(), chunk.data()));
  std::printf("the real table: a prompt chunk of %zu positions, nothing cached, in %.1f ms\n", ids.size() / h.heads(),
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  check_ticket(rd, h, ids);
  std::printf("the real table (%s, %s%s): %zu rows checked; %s\n", ple.c_str(), dev.c_str(),
              rot ? ", rotational" : "", ids.size(), rd.line().c_str());
  std::printf("PASS\n");
  return 0;
}
