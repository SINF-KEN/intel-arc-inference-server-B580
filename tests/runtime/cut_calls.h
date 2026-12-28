#pragma once
// A prompt read in cut calls beside a decoding request (prefill_runs with one run a call, only the last one `last`, each
// call's `reach` the prompt's end), against the same prompt read alone: the state saved at its end (the drafter's ring
// in it), its KV and the ids after it are byte for byte those of
//   the same cuts, each a prefill() of its own (every call with its head, its taps and the scratch lent back);
//   the prompt in one prefill().
// Request `slot` + 1 decodes `beside` between the calls.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <vector>

struct CutCase {
  uint32_t rows;       // a call's
  uint32_t pass_cap;   // two cards: a pass's rows (0: the engine's own)
};

template <class E>
struct CutHooks {
  std::function<uint32_t(std::span<const uint32_t>)> prefill;   // the selected request's next ids: its head's id
  // one prefill_runs call (its pass cap); the prompt's last one: its head's id
  std::function<uint32_t(const typename E::PrefillRunIn&, uint32_t)> run;
  std::function<std::vector<uint32_t>(uint32_t)> follow;   // the ids after the first one
  std::function<void()> beside;                            // a step of the other request
};

template <class E>
int cut_calls(E& e, uint32_t slot, const std::vector<uint32_t>& ids, std::span<const CutCase> cases, const CutHooks<E>& h) {
  struct End {
    std::vector<std::byte> state, kv;
    std::vector<uint32_t> next;
  };
  const auto n = uint32_t(ids.size());
  const auto start = [&] {
    e.select(slot);
    e.reset();
  };
  // the state at the prompt's end, then the ids after it
  const auto save = [&](End& x, uint32_t next) {
    x.state.resize(e.state_bytes());
    x.kv.resize(e.kv_bytes(n));
    e.save_state(x.state.data());
    e.save_kv(0, n, x.kv.data());
    x.next = h.follow(next);
    x.next.push_back(next);
  };
  int bad = 0;
  End alone;
  start();
  save(alone, h.prefill(ids));
  for (const CutCase& c : cases) {
    End own, cut;
    start();
    uint32_t next = 0;
    for (uint32_t at = 0; at < n; at += c.rows) next = h.prefill(std::span(ids).subspan(at, std::min(c.rows, n - at)));
    save(own, next);
    start();
    for (uint32_t at = 0; at < n; at += c.rows) {
      typename E::PrefillRunIn r;
      r.slot = slot;
      r.ids = ids.data() + at;
      r.n = std::min(c.rows, n - at);
      r.last = at + r.n == n;
      r.reach = n;
      next = h.run(r, c.pass_cap);
      if (r.last) continue;
      e.select(slot + 1);
      h.beside();
    }
    e.select(slot);
    save(cut, next);
    const auto said = [&](const char* what, const End& ref) {
      const auto first = [](const auto& a, const auto& b) {
        return size_t(std::ranges::mismatch(a, b).in1 - a.begin());
      };
      const bool same = cut.state == ref.state && cut.kv == ref.kv && cut.next == ref.next;
      std::printf("cut calls: %u ids in calls of %u rows (pass cap %u) against %s: %s\n", n, c.rows, c.pass_cap, what,
                  same ? "state, KV and ids equal" : "DIFFER");
      if (!same)
        std::printf("  the state equal up to byte %zu of %zu, the KV up to %zu of %zu, the ids up to %zu of %zu\n",
                    first(cut.state, ref.state), ref.state.size(), first(cut.kv, ref.kv), ref.kv.size(),
                    first(cut.next, ref.next), ref.next.size());
      bad += !same;
    };
    said("the same cuts alone", own);
    said("the prompt alone", alone);
  }
  start();
  return bad;
}
