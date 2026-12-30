// b70-serve's flags by what a model is (cli/serve_flag_table.h), host only: a flag of a property the model lacks is
// refused with the flag's name and what the model does instead; a flag only some models name is one line where it changes
// nothing; a flag not given says nothing; every row names a flag once.
#include <cstdio>
#include <stdexcept>
#include <string>

#include "check.h"
#include "cli/serve_flag_table.h"

using namespace cli::serve;

namespace {

std::string refusal(const Flags& f, const ModelFlags& m) {
  try {
    (void)check_flags(f, m);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

}  // namespace

int main() {
  const ModelFlags dense{.model = "Dense"};
  const ModelFlags experts{.model = "Experts", .takes = {"--host-experts", "--n-gram-location"}};
  const ModelFlags blind{.model = "Blind", .pictures = false};
  const ModelFlags routes{.model = "Routes", .writes = false, .chat = false, .pictures = false};

  {
    Flags f;
    f.ram_gb.given = true;
    f.ram_gb.value = "26.5";
    CHECK_EQ(check_flags(f, dense).size(), size_t(1));
    CHECK(check_flags(f, {.model = "Mistral 5", .takes = {"--ram-gb"}}).empty());
  }

  // nothing given: nothing said, by any model
  for (const ModelFlags* m : {&dense, &experts, &blind, &routes}) CHECK(check_flags(Flags{}, *m).empty());

  {   // a flag that changes nothing: one line; the model that takes it says nothing
    Flags f;
    f.n_gram_location.given = true, f.n_gram_location.value = cli::NGramLocation::Ram;
    f.host_experts.value = "cpu";
    const std::vector<std::string> lines = check_flags(f, dense);
    CHECK_EQ(lines.size(), size_t(2));
    CHECK_EQ(lines[0], std::string("--host-experts has no effect on Dense (it keeps every weight on the cards)"));
    CHECK_EQ(lines[1], std::string("--n-gram-location has no effect on Dense (it has no n-gram table)"));
    CHECK(check_flags(f, experts).empty());
    f = {};   // the default asked for asks nothing of a model without a table
    f.n_gram_location.given = true;
    CHECK(check_flags(f, dense).empty());
  }
  {   // a model without pictures: the flags of the image tower, and no other
    Flags f;
    f.kv_cache = "int8";
    f.spec = "off";
    CHECK(check_flags(f, blind).empty());
    f.vision = "on";
    CHECK_EQ(refusal(f, blind), std::string("--vision: Blind reads no images: it takes no image parts; drop the flag"));
    CHECK(check_flags(f, dense).empty());
    f = {};
    f.vision_min_pixels = {4096, true};
    CHECK_EQ(refusal(f, blind), std::string("--vision-min-pixels: Blind reads no images: it takes no image parts; drop the flag"));
    f.vision_min_pixels.given = false;
    f.vision_sidecar = "on";
    CHECK_EQ(refusal(f, blind), std::string("--vision-sidecar: Blind reads no images: it takes no image parts; drop the flag"));
    CHECK(check_flags(f, dense).empty());
  }
  {   // a model that does not write and serves no chat routes: every flag of the table is refused by name, but for those
      // that change nothing on it and those another model names
    const auto one = [](auto set) {
      Flags f;
      set(f);
      return f;
    };
    CHECK_EQ(refusal(one([](Flags& f) { f.spec = "off"; }), routes),
             std::string("--spec: Routes writes no text: it answers from one read of the request and drafts nothing; drop "
                         "the flag"));
    CHECK_EQ(refusal(one([](Flags& f) { f.override_generation_config = "{}"; }), routes),
             std::string("--override-generation-config: Routes writes no text: it samples nothing; drop the flag"));
    CHECK_EQ(refusal(one([](Flags& f) { f.reasoning_budget = "0"; }), routes),
             std::string("--reasoning-budget: Routes serves no chat routes: it does not reason before it answers; drop the "
                         "flag"));
    const Flags given[] = {one([](Flags& f) { f.request_timeout = 30; }), one([](Flags& f) { f.kv_cache = "int8"; }),
                           one([](Flags& f) { f.vision = "on"; }), one([](Flags& f) { f.vision_max_pixels.given = true; }),
                           one([](Flags& f) { f.limit_mm_per_prompt.given = true; }),
                           one([](Flags& f) { f.deterministic = true; }), one([](Flags& f) { f.spec_max.given = true; }),
                           one([](Flags& f) { f.draft_model.given = true; }), one([](Flags& f) { f.prefix_cache_gb = "4"; }),
                           one([](Flags& f) { f.prefix_cache_disk = "/tmp"; }),
                           one([](Flags& f) { f.prefix_cache_disk_gb = "4"; }),
                           one([](Flags& f) { f.prefix_split_last = true; }), one([](Flags& f) { f.session_record = true; }),
                           one([](Flags& f) { f.session_lookup = true; }), one([](Flags& f) { f.thinking_key_file = "k"; }),
                           one([](Flags& f) { f.log_requests = "/tmp"; })};
    for (const Flags& f : given) {
      const std::string why = refusal(f, routes);
      CHECK(why.starts_with("--") && why.contains(": Routes ") && why.ends_with("; drop the flag"));
      CHECK(check_flags(f, dense).empty());
    }
    // what every model takes: the cards, the requests at once, the longest run, the traces
    Flags all;
    all.max_len = "8192";
    all.max_num_seqs.given = true;
    all.parallel = cli::Parallel::One;
    all.metrics = true;
    all.otlp_traces_endpoint = "http://localhost:4318/v1/traces";
    CHECK(check_flags(all, routes).empty());
  }
  // every row names a flag once
  for (const FlagRow& a : flag_table()) {
    int n = 0;
    for (const FlagRow& b : flag_table()) n += std::string(a.name) == b.name;
    CHECK_EQ(n, 1);
  }
  std::printf("serve_flag_table_test ok\n");
  return 0;
}
