#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace runtime {

// A draft submitted behind a verify (runtime/held_draft.h) is asked for before that verify says what its requests kept,
// so at the K of the round before its own: a draft of just that many caps the next round where a text turned likelier.
// So the runs (`runs[i].k`) are drafted deeper where that costs nothing: a draft more for the shallowest at a time, each
// up to `most`, while the draft stays on the lists it takes. `lists(runs)` names those, a default value where none take
// the runs.
template <class Run, class Lists>
void draft_deeper(std::vector<Run>& runs, std::vector<uint32_t> most, Lists&& lists) {
  const auto taken = lists(runs);
  if (taken == decltype(taken){}) return;
  for (;;) {
    size_t at = runs.size();
    for (size_t i = 0; i < runs.size(); ++i)
      if (runs[i].k < most[i] && (at == runs.size() || runs[i].k < runs[at].k)) at = i;
    if (at == runs.size()) return;
    ++runs[at].k;
    if (lists(runs) != taken) most[at] = --runs[at].k;   // no room for it
  }
}

}  // namespace runtime
