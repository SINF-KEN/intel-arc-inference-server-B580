#pragma once

#include <memory>
#include <string>

#include <nlohmann/json.hpp>

namespace chat {

class Template {
 public:
  explicit Template(const std::string& snapshot_dir);
  // the template's source from `template_file` instead of the
  // snapshot's chat_template.jinja / tokenizer_config.json string; BOS / EOS still from the snapshot's
  // tokenizer_config.json.
  Template(const std::string& snapshot_dir, const std::string& template_file);
  ~Template();

  Template(const Template&) = delete("owns the parsed template; pass it by reference");
  Template& operator=(const Template&) = delete("owns the parsed template; pass it by reference");

  // `messages` and `tools` are rendered in their own key order (the template's tojson and `| items` print it, as
  // transformers' Jinja does over Python dicts); a nlohmann::json argument converts in its sorted order.
  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                     bool enable_thinking) const;
  // `kwargs` (an object, or null) are the request's chat_template_kwargs - template
  // variables beside enable_thinking, e.g. Kolibri-1's reasoning_effort.
  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                     bool enable_thinking, const nlohmann::json& kwargs) const;
  const std::string& bos_token() const;
  const std::string& eos_token() const;
  // the sha256 (hex) of the template source as read (before any fallback / patch keyed on it).
  const std::string& source_sha256() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// SHA-256 of `bytes`, lower-case hex (FIPS 180-4).
std::string sha256_hex(const std::string& bytes);

}  // namespace chat
