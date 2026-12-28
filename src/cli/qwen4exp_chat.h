#pragma once
// what b70-serve sets in server::Options for Qwen3.8-Flash-Next (model_type qwen4_exp) - the request
// path is the Qwen family's, unchanged. Host-only (no Level Zero type): b70-serve's dispatch (cli/qwen4exp_serve.h)
// and tests/server/qwen4exp_server_test.cc call the same function, so the test pins what the server runs.
//
//   - the chat format: config.json's model_type through server::ChatFormat::for_model_type - Qwen4-35B-A3B / Qwen4-27B
//     (qwen4_moe, qwen4) are Kind::Qwen4, the release's own encoder (server/chat_qwen4.h); Qwen3.8-Flash-Next
//     ("qwen4_exp") is Kind::Qwen (anything not listed): the
//     template reads enable_thinking only (Qwen3.8's, byte for byte - sha256 c3cf9e34...),
//     the output opens with reasoning when the prompt ends in "<think>\n", tool calls are Qwen XML
//     (server::OutputStream). The template also reads `reasoning_effort`, which the Qwen kind does not forward
//     (ChatFormat::template_kwargs() is false) - exactly as for Qwen3.8;
//   - EOS: generation_config.json's [248046 <|im_end|>, 248044 <|endoftext|>] (b70-serve reads it for every model);
//   - the sampling defaults are generation_config.json's (T 1.0 / top-p 0.95 / top-k 20), which b70-serve reads for
//     every model and sets beside these (Options::sampling_defaults).
#include <cstdint>
#include <string>
#include <vector>

#include "server/chat_format.h"
#include "server/server.h"

namespace cli::qwen4exp {

inline constexpr const char* kModelType = "qwen4_exp";

inline void chat_options(server::Options& options, const std::vector<uint32_t>& eos,
                         const std::string& model_type = kModelType) {
  options.chat_format = server::ChatFormat::for_model_type(model_type);
  options.eos_ids = eos;
}

}  // namespace cli::qwen4exp
