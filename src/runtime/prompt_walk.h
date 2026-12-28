#pragma once
// A prompt call that reads on over its snapshot points. An engine whose chunks run into each other - the next one's first
// layers beside this one's last - has nothing to run between two calls, on two cards 97 ms a call of 4,096 ids with
// Inkling 2 Mini. So a prompt that nobody waits behind is read in one call, its snapshots taken on the way, and the call
// ends early when somebody does.
#include <cstdint>
#include <functional>

namespace runtime {

struct PromptWalk {
  // The request stands at the snapshot point `end` inside the call: save_state and save_kv give it as it is there, while
  // the chunks behind it run. Empty: no snapshots. Not called for the call's own end.
  std::function<void(uint32_t end)> at;
  // Asked before each further chunk: true ends the call behind the chunks already started, at a snapshot point where `at`
  // is set. The engine's position says where; a call that ended early runs no head.
  std::function<bool()> stop;
  uint32_t rows = 0;   // the most rows in flight, what somebody may have to wait for (0: the engine's own)
  bool to_end = true;  // the call's end is the prompt pass's: the grid point before it is a snapshot point too
};

}  // namespace runtime
