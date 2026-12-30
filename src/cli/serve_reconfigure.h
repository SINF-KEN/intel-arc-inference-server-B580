#pragma once
// b70-serve's reconfigure in place (POST /v1/control/reconfigure, server::Options::reconfigure): the settings that
// change only how the loaded model runs, switched between requests without a reload; every other flag is refused as
// needing a restart. A key is a flag of `Flags` (cli/flags.h) without "--", its value a string or a non-negative integer:
//   spec           what the server started with (mtp, dflash; auto when it started with auto) or off
//   spec-max       its drafts a request a round, 1 up to what it started with (kept while off)
// (prefix-cache-gb and prefix-cache-disk-gb are the server's own options: server::Server switches them.)
#include <cstdint>
#include <functional>
#include <memory>
#include <meta>
#include <string>

#include <nlohmann/json.hpp>

#include "cli/flags.h"
#include "server/server.h"

namespace cli {

// What a b70-serve switches in place, as it started.
struct InPlace {
  std::string spec = "off";   // how it drafts (resolved: mtp, dflash, copies), "off" not
  bool spec_auto = false;     // it came from --spec auto
  uint32_t spec_max = 0;      // its drafts at the start; 0: no drafter
  // The copies draft with up to `k` ids, or not at all (on == false), and `opts` says so.
  std::function<void(uint32_t k, bool on, server::Options& opts)> set{};
};

// Why a flag that is not switched in place needs a restart.
inline std::string restart_reason(const std::string& key) {
  if (key == "kv-cache" || key == "max-len" || key == "max-num-seqs")
    return "needs a restart: it changes the memory plan";
  if (key == "parallel") return "needs a restart: it decides how the model sits on the cards";
  if (key == "prefill-backend")
    return "needs a restart: the prompt pass's buffers (and with l0-int8 the KV cache's form) are planned at startup";
  if (key == "prefill-chunk") return "needs a restart: the prompt pass's buffers are planned at startup";
  if (key == "draft-model" || key == "host-experts" || key == "ram-gb") return "needs a restart: it changes what is loaded";
  return "needs a restart: it is read at startup only";
}

// The server's reconfigure callback over `in`.
template <class Flags>
server::Reconfigure reconfigure(InPlace in) {
  struct State {
    InPlace in;
    bool on;
    uint32_t k;
  };
  auto st = std::make_shared<State>(State{std::move(in), false, 0});
  st->on = st->in.spec != "off";
  st->k = st->in.spec_max;
  return [st](const nlohmann::json& settings, server::Options& opts) {
    server::Reconfigured r;
    bool spec_changed = false;
    for (const auto& [key, v] : settings.items()) {
      bool known = false;
      template for (constexpr std::meta::info m : cli::flags::members<Flags>())
        known = known || "--" + key == cli::flags::flag_name(std::meta::identifier_of(m));
      if (!known) {
        r.refused.push_back({key, key == "model" ? "serving another model needs a restart" : "not a b70-serve flag"});
        continue;
      }
      std::string value;
      if (v.is_string()) value = v.get<std::string>();
      else if (v.is_number_unsigned() || (v.is_number_integer() && v.get<int64_t>() >= 0)) value = std::to_string(v.get<uint64_t>());
      else {
        r.refused.push_back({key, "expects a string or a non-negative integer, as on the command line"});
        continue;
      }
      InPlace& in = st->in;
      const std::string spec_now = st->on ? in.spec : "off";
      if (key == "spec") {
        const bool is_auto = value == "auto" && in.spec_auto;   // auto is what it resolved to at startup
        const bool on = is_auto ? in.spec != "off" : value != "off";
        if (on && !is_auto && value != in.spec) {
          r.refused.push_back({key, "--spec " + value + " needs a restart: this server " +
                                        (in.spec == "off" ? std::string("drafts with nothing; it stays off")
                                                          : "switches between " + in.spec + " and off")});
          continue;
        }
        if (on != st->on) r.applied.push_back({key, spec_now, on ? in.spec : "off"});
        st->on = on;
        spec_changed = true;
      } else if (key == "spec-max") {
        uint32_t k = 0;
        try {
          k = cli::flags::parse_u32("--spec-max", value);
        } catch (const std::exception& e) {
          r.refused.push_back({key, e.what()});
          continue;
        }
        if (in.spec_max == 0) {
          r.refused.push_back({key, "this server started without a drafter"});
          continue;
        }
        if (k == 0 || k > in.spec_max) {
          r.refused.push_back({key, "--spec-max " + value + ": this server's " + in.spec + " runs K 1.." +
                                        std::to_string(in.spec_max) + "; a larger K needs a restart"});
          continue;
        }
        if (k != st->k) r.applied.push_back({key, std::to_string(st->k), std::to_string(k)});
        st->k = k;
        spec_changed = true;
      } else {
        r.refused.push_back({key, restart_reason(key)});
      }
    }
    if (spec_changed) st->in.set(st->k, st->on, opts);
    return r;
  };
}

}  // namespace cli
