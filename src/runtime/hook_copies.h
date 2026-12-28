#pragma once
#include <stdexcept>

namespace runtime {

// A prompt pass that throws ends its block hooks' copies to host memory first, so what the hooks stored is whole. It
// throws this in place of its own error when they did not end within its bound: a copy may still write to the memory the
// hooks gave it, which must hold nothing else and is never read.
struct HookCopiesRunning : std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace runtime
