#pragma once
#include <cstdint>
#include <exception>
#include <functional>
#include <vector>

#include "l0/sync_event.h"
#include "runtime/tap_drafter.h"

// The next round's draft submitted behind the verify that still runs (the engines' draft_behind, draft_go, draft_drop
// and draft_end; cli::SlotsEngineT asks for it).
//
// Everything a batched draft takes from the host - each request's position and pending id, its walk's key, the rows of
// the verify it keeps for the drafter's ring - its lists copy in from host memory when they start, so they are submitted
// while the verify runs and wait on the cards behind a gate (l0::Gate). When the verify has ended the host keeps or
// drops its drafts, commits, writes those tables and opens the gate; what it does afterwards runs beside the draft.
//
//   draft_behind(runs)   the requests the next verify_rows is followed by, and the deepest K of each. The verify submits
//                        them where one list a card takes all its rows and one pass (or a pass a group) their drafts.
//   draft_shut()         after that verify: whether they wait on the cards. Until draft_go or draft_drop nothing else may
//                        run on the cards: the caller reads host memory alone.
//   draft_go()           every one of the runs has its commit made (deferred): the draft starts from there.
//   draft_drop()         the draft starts with no request in it, so nothing is drafted or stored, and is waited for: for a
//                        step that needs a card before its commits.
//   draft_end()          the draft waited for: its drafts are in the requests' Controls and readbacks, as after
//                        draft_tap_rows. Every call that needs a card, a Control or the drafter runs it first.
//   recommit(j, id)      a request's last commit shortened to its first j + 1 rows, before anything has read it but the
//                        draft: the rows past them stay in the drafter's ring, where they change a draft and never an id.
namespace runtime {

struct HeldDraft {
  enum class At : uint8_t {
    None,    // no draft asked for, or its end waited for
    Asked,   // for the next verify
    Shut,    // on the cards, behind the gate
    Runs,    // the gate is open
  };
  At at = At::None;
  bool empty = false;   // released with no request in it
  std::vector<std::vector<TapDrafter::DraftRun>> passes = {};
  std::vector<TapDrafter::RowsCommit> most = {};   // the verify's runs: the rows each may keep

  bool on_cards() const { return at == At::Shut || at == At::Runs; }

  // The tables written - `fill(false)` the requests' commits and starts, `fill(true)` none - and the gate opened. A
  // table that cannot be written leaves the lists to run with nothing in them; its error is returned.
  std::exception_ptr release(l0::Gate& gate, bool none, std::function_ref<void(bool none)> fill) {
    std::exception_ptr err;
    try {
      fill(none);
    } catch (...) {
      err = std::current_exception();
      none = true;
      fill(true);
    }
    empty = none;
    at = At::Runs;
    gate.open();
    return err;
  }
};

}  // namespace runtime
