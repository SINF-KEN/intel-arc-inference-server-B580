#pragma once
#include <optional>
#include <string>

#include "common/enum_reflect.h"

// Which backend Engine::prefill() runs a chunk on. Header-only and
// dependency-free so runtime/engine.h (the decode library) can name it without linking the
// prefill host library. Both run every GEMM on the Level Zero list; L0Int8 is L0 for
// everything but the int4 linears (attention, GDN, norms, the head, replay and the launch
// accounting of everything else are the same walk).
namespace runtime {

// The names are the CLIs' --prefill-backend spellings.
enum class PrefillBackend {
  L0 [[=common::Name("l0")]],            // every GEMM on the Level Zero list, no host waits (the default)
  L0Int8 [[=common::Name("l0-int8")]],   // L0, with the int4 linears on the h8 int8 path (opt-in): every prompt
                                         // linear, the mixer's too
};

inline const char* prefill_backend_name(PrefillBackend b) { return common::enum_name(b); }

// The two spellings the CLIs accept. Returns false on anything else.
inline bool parse_prefill_backend(const std::string& s, PrefillBackend& out) {
  const std::optional<PrefillBackend> b = common::enum_parse<PrefillBackend>(s);
  if (b) out = *b;
  return b.has_value();
}

}  // namespace runtime
