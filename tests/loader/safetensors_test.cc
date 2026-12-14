#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <unistd.h>
#include <vector>
#include "check.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"

// Writes one safetensors file: 8-byte LE header length, header JSON, data.
static void write_st(const std::string& path, const std::string& header,
                     const std::vector<uint8_t>& data) {
  std::ofstream f(path, std::ios::binary);
  uint64_t n = header.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(header.data(), std::streamsize(header.size()));
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
}

int main() {
  // per process: two validation streams (one per card) may run this test at once
  const std::string dir = "/tmp/b70_st_test." + std::to_string(getpid());
  std::remove((dir + "/a.safetensors").c_str());
  std::remove((dir + "/b.safetensors").c_str());
  std::remove((dir + "/model.safetensors.index.json").c_str());
  std::remove((dir + "/config.json").c_str());
  std::remove((dir + "/c.safetensors").c_str());
  std::remove((dir + "/d.safetensors").c_str());
  std::remove((dir + "/trunc.safetensors").c_str());
  // GCC's warn_unused_result on system() is not silenced by a (void) cast,
  // so the result is checked instead (-Werror is live).
  CHECK(system(("mkdir -p " + dir).c_str()) == 0);

  // t0: 4 bf16 values in a.safetensors; t1: 8 bytes I32 in b.safetensors;
  // "dup" appears in BOTH files with different bytes - the index points at b.
  std::vector<uint8_t> da = {1, 0, 2, 0, 3, 0, 4, 0, /*dup in a:*/ 0xAA, 0xAA};
  std::vector<uint8_t> db = {5, 0, 0, 0, 6, 0, 0, 0, /*dup in b:*/ 0xBB, 0xBB};
  write_st(dir + "/a.safetensors",
           R"({"t0":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},)"
           R"("dup":{"dtype":"BF16","shape":[1],"data_offsets":[8,10]}})", da);
  write_st(dir + "/b.safetensors",
           R"({"t1":{"dtype":"I32","shape":[2],"data_offsets":[0,8]},)"
           R"("dup":{"dtype":"BF16","shape":[1],"data_offsets":[8,10]}})", db);
  std::ofstream(dir + "/model.safetensors.index.json")
      << R"({"metadata":{},"weight_map":{"t0":"a.safetensors","t1":"b.safetensors","dup":"b.safetensors"}})";
  std::ofstream(dir + "/config.json") << "{}";

  // resolve_snapshot: a directory with config.json resolves to itself.
  std::string snap = loader::resolve_snapshot(dir);
  CHECK(snap.back() == '/');

  loader::SafetensorsSet set(snap);
  CHECK_EQ(set.tensors().size(), size_t(3));
  const auto& t0 = set.tensors().at("t0");
  CHECK_EQ(t0.dtype, std::string("BF16"));
  CHECK_EQ(t0.shape[0], uint64_t(2));
  CHECK_EQ(set.bytes(t0), size_t(8));
  CHECK_EQ(set.data(t0)[0], uint8_t(1));
  const auto& t1 = set.tensors().at("t1");
  // The data section starts at 8 + header_len and this fixture's header is
  // written 8-aligned, so the cast is safe by construction.
  CHECK_EQ(reinterpret_cast<const uint32_t*>(set.data(t1))[1], uint32_t(6));
  // Dedup by index: "dup" must come from b.safetensors.
  const auto& dup = set.tensors().at("dup");
  CHECK_EQ(set.data(dup)[0], uint8_t(0xBB));

  // Missing tensor in named file -> throw naming both.
  std::ofstream(dir + "/model.safetensors.index.json")
      << R"({"weight_map":{"ghost":"a.safetensors"}})";
  bool threw = false;
  try { loader::SafetensorsSet bad(snap); } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("ghost") != std::string::npos;
  }
  CHECK(threw);

  // `skip`: a file holding only skipped tensors is never opened (here it does not exist); a skipped tensor in a file
  // that is read stays in.
  std::ofstream(dir + "/model.safetensors.index.json")
      << R"({"weight_map":{"t0":"a.safetensors","dup":"a.safetensors","s0":"gone.safetensors","s1":"gone.safetensors"}})";
  {
    // std::function spelled out: a capture-free lambda also converts to the single_file_ok bool
    const std::function<bool(const std::string&)> skip = [](const std::string& n) { return n[0] == 's' || n == "dup"; };
    loader::SafetensorsSet slim(snap, skip);
    CHECK_EQ(slim.tensors().size(), size_t(2));
    CHECK_EQ(slim.data(slim.tensors().at("t0"))[0], uint8_t(1));
    CHECK_EQ(slim.data(slim.tensors().at("dup"))[0], uint8_t(0xAA));
  }
  // A missing file with any tensor that is not skipped is still an error naming it.
  threw = false;
  try {
    const std::function<bool(const std::string&)> skip_s0 = [](const std::string& n) { return n == "s0"; };
    loader::SafetensorsSet bad(snap, skip_s0);
  }
  catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("gone.safetensors") != std::string::npos;
  }
  CHECK(threw);

  // A header length of UINT64_MAX must not wrap the bounds check: an 8-byte
  // file has a 0-byte header, so parse_header rejects it instead of building a
  // ~2^64-long view over the mapping.
  {
    std::ofstream f(dir + "/trunc.safetensors", std::ios::binary);
    uint64_t huge = ~uint64_t(0);
    f.write(reinterpret_cast<const char*>(&huge), 8);
  }
  threw = false;
  try {
    loader::MappedFile mf(dir + "/trunc.safetensors");
    CHECK_EQ(mf.size(), size_t(8));
    loader::SafetensorsSet::parse_header(mf.data(), mf.size());
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("header length") != std::string::npos;
  }
  CHECK(threw);

  // data_offsets past the end of the data section -> throw naming the tensor.
  write_st(dir + "/c.safetensors",
           R"({"big":{"dtype":"BF16","shape":[524288],"data_offsets":[0,1048576]}})",
           std::vector<uint8_t>(8, 0));
  std::ofstream(dir + "/model.safetensors.index.json")
      << R"({"weight_map":{"big":"c.safetensors"}})";
  threw = false;
  try { loader::SafetensorsSet oob(snap); } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("big") != std::string::npos;
  }
  CHECK(threw);

  // read_mapped: unaligned multi-page range plus sub-page buffered range across multiple readers.
  {
    std::vector<uint8_t> dd(20480);
    for (size_t i = 0; i < dd.size(); ++i) dd[i] = uint8_t((i * 31 + 7) & 0xFF);
    write_st(dir + "/d.safetensors",
             R"({"wide":{"dtype":"BF16","shape":[8242],"data_offsets":[18,16502]},)"
             R"("tail":{"dtype":"BF16","shape":[250],"data_offsets":[17002,17502]}})", dd);
    std::ofstream(dir + "/model.safetensors.index.json")
        << R"({"weight_map":{"wide":"d.safetensors","tail":"d.safetensors"}})";
    loader::SafetensorsSet mapped(snap);
    const auto& wide = mapped.tensors().at("wide");
    const auto& tail = mapped.tensors().at("tail");
    const auto rs = mapped.ranges({&wide, &tail});
    CHECK_EQ(mapped.read_mapped(rs, 2), size_t(16484 + 500));
    CHECK(std::memcmp(mapped.data(wide), dd.data() + 18, 16484) == 0);
    CHECK(std::memcmp(mapped.data(tail), dd.data() + 17002, 500) == 0);
    mapped.release_mapped(rs);
    CHECK(std::memcmp(mapped.data(wide), dd.data() + 18, 16484) == 0);
    CHECK(std::memcmp(mapped.data(tail), dd.data() + 17002, 500) == 0);
  }

  // Repo-id resolution failure names the path it tried.
  threw = false;
  try { loader::resolve_snapshot("no-such-org/no-such-model"); }
  catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("models--no-such-org--no-such-model") != std::string::npos;
  }
  CHECK(threw);
  std::puts("safetensors_test OK");
  return 0;
}
