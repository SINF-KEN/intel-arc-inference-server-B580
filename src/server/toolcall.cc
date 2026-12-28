#include "server/toolcall.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <format>
#include <set>
#include <utility>

#include "server/json_exact.h"

namespace server {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;   // tool-call arguments keep the model's key order

constexpr const char* kThinkEnd = "</think>";
constexpr const char* kCallBegin = "<tool_call>";
constexpr const char* kCallEnd = "</tool_call>";
constexpr const char* kFunction = "<function=";
constexpr const char* kFunctionEnd = "</function>";
constexpr const char* kParameter = "<parameter=";
constexpr const char* kParameterEnd = "</parameter>";

bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

std::string rtrim(const std::string& s) {
  size_t n = s.size();
  while (n > 0 && is_ws(s[n - 1])) --n;
  return s.substr(0, n);
}

std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && is_ws(s[b])) ++b;
  return rtrim(s.substr(b));
}

bool starts_at(const std::string& s, size_t at, const char* tag) {
  return s.compare(at, std::char_traits<char>::length(tag), tag) == 0;
}

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

uint64_t next_seed() {
  static const uint64_t nonce = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count()) ^
      static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
  static std::atomic<uint64_t> counter{0};
  return splitmix64(nonce + 0x632BE59BD9B4E019ull * ++counter);
}

std::string call_id(uint64_t seed, uint32_t index) {
  const uint64_t a = splitmix64(seed ^ (2ull * index + 1));
  const uint64_t b = splitmix64(a);
  std::string buf;
  buf = std::format("call_{:016x}{:08x}", static_cast<unsigned long long>(a),
    static_cast<unsigned long long>(b & 0xFFFFFFFFull));
  return buf;
}

// The JSON types a parameter's schema allows, as bits; kAny where it says nothing about the type.
// A number is an integer (kInteger) or one with a fraction or an exponent (kFraction): "integer" allows the first,
// "number" both.
enum : unsigned { kString = 1, kInteger = 2, kBoolean = 4, kNull = 8, kArray = 16, kObject = 32, kFraction = 64, kAny = 127 };

// (an integer of more than 64 bits, server/json_exact.h, is a number)
unsigned type_of_value(const auto& v) {
  if (v.is_string()) return kString;
  if (v.is_number_float()) return kFraction;
  if (v.is_number() || v.is_binary()) return kInteger;
  if (v.is_boolean()) return kBoolean;
  if (v.is_null()) return kNull;
  return v.is_array() ? kArray : kObject;
}

// "type": a name or a list of names. A name outside JSON Schema's says nothing.
unsigned named_types(const json& type) {
  const auto one = [](const json& name) -> unsigned {
    if (name == "string") return kString;
    if (name == "number") return kInteger | kFraction;
    if (name == "integer") return kInteger;
    if (name == "boolean") return kBoolean;
    if (name == "null") return kNull;
    if (name == "array") return kArray;
    if (name == "object") return kObject;
    return kAny;
  };
  if (!type.is_array()) return one(type);
  unsigned allowed = 0;
  for (const json& name : type) allowed |= one(name);
  return allowed;
}

// One reading of a parameter's schema: the tool's parameters, where a "$ref" points ("#/$defs/Name"), the references
// being followed (one that leads back to itself says nothing) and the schemas it may still visit (a schema wider
// than that says nothing past it).
struct SchemaWalk {
  explicit SchemaWalk(const json& parameters) : root(parameters) {}
  const json& root;
  std::set<std::string> refs;
  int left = 512;
  // the schema `schema`'s "$ref" names, while it is being read; null: none, or one already being followed
  const json* follow(const json& schema, std::string& path) {
    const auto ref = schema.find("$ref");
    if (ref == schema.end() || !ref->is_string()) return nullptr;
    path = ref->get<std::string>();
    if (!path.starts_with("#/") || refs.contains(path)) return nullptr;
    try {
      const json& target = root.at(json::json_pointer(path.substr(1)));
      refs.insert(path);
      return &target;
    } catch (const json::exception&) {   // it points at nothing
      return nullptr;
    }
  }
};

// The types `schema` allows: its "type", the types of its "enum" values and its "const", the union of its "anyOf" /
// "oneOf" branches, every "allOf" branch, what its "$ref" allows, and null beside them where "nullable" is true.
// Where the keywords contradict each other "type" decides (a string with an enum of numbers is a string); without
// one they say nothing.
unsigned allowed_types(const json& schema, SchemaWalk& walk) {
  if (!schema.is_object() || --walk.left < 0) return kAny;
  unsigned allowed = kAny;
  std::string path;
  if (const json* target = walk.follow(schema, path)) {
    allowed &= allowed_types(*target, walk);
    walk.refs.erase(path);
  }
  if (const auto values = schema.find("enum"); values != schema.end() && values->is_array() && !values->empty()) {
    unsigned listed = 0;
    for (const json& v : *values) listed |= type_of_value(v);
    allowed &= listed;
  }
  if (const auto value = schema.find("const"); value != schema.end()) allowed &= type_of_value(*value);
  for (const char* key : {"anyOf", "oneOf"}) {
    const auto branches = schema.find(key);
    if (branches == schema.end() || !branches->is_array() || branches->empty()) continue;
    unsigned any = 0;
    for (const json& branch : *branches) any |= allowed_types(branch, walk);
    allowed &= any;
  }
  if (const auto all = schema.find("allOf"); all != schema.end() && all->is_array())
    for (const json& branch : *all) allowed &= allowed_types(branch, walk);
  unsigned typed = kAny;
  if (const auto type = schema.find("type"); type != schema.end()) typed = named_types(*type);
  allowed = (allowed & typed) != 0 ? allowed & typed : typed;
  if (const auto nullable = schema.find("nullable"); nullable != schema.end() && *nullable == true) allowed |= kNull;
  return allowed == 0 ? kAny : allowed;
}

// The schema of `key` of `function` and the tool's parameters it sits in; null when the tools hold no such tool or
// parameter.
const json* parameter_schema(const std::string& function, const std::string& key, const json& tools, const json*& root) {
  if (!tools.is_array()) return nullptr;
  for (const json& tool : tools) {
    if (!tool.is_object()) continue;
    const json& fn = tool.contains("function") ? tool.at("function") : tool;
    if (!fn.is_object() || !fn.contains("name") || fn.at("name") != function) continue;
    if (!fn.contains("parameters") || !fn.at("parameters").is_object()) return nullptr;
    root = &fn.at("parameters");
    const auto props = root->find("properties");
    if (props == root->end() || !props->is_object() || !props->contains(key)) return nullptr;
    return &props->at(key);
  }
  return nullptr;
}

// The types the tool's schema allows for `key` of `function`; kAny when it holds no such tool or parameter.
unsigned parameter_types(const std::string& function, const std::string& key, const json& tools) {
  const json* root = nullptr;
  const json* schema = parameter_schema(function, key, tools, root);
  if (schema == nullptr) return kAny;
  SchemaWalk walk(*root);
  return allowed_types(*schema, walk);
}

bool string_only(unsigned allowed) { return allowed == kString || allowed == (kString | kNull); }

// TextForm::listed's walk: false where the schema lists no finite set of values. `null`: the schema allows null,
// so a listed null is the text `null`.
bool collect_texts(const json& schema, SchemaWalk& walk, bool null, std::vector<std::string>& out) {
  if (!schema.is_object() || --walk.left < 0) return false;
  const auto add = [&](const json& v) {
    if (v.is_string()) out.push_back(v.get<std::string>());
    else if (v.is_null() && null) out.push_back("null");
  };
  if (const auto values = schema.find("enum"); values != schema.end() && values->is_array()) {
    for (const json& v : *values) add(v);
    return true;
  }
  if (const auto value = schema.find("const"); value != schema.end()) return add(*value), true;
  for (const char* key : {"anyOf", "oneOf", "allOf"}) {
    const auto branches = schema.find(key);
    if (branches == schema.end() || !branches->is_array() || branches->empty()) continue;
    if (key == std::string("allOf") && branches->size() != 1) return false;
    for (const json& branch : *branches)
      if (!collect_texts(branch, walk, null, out)) return false;
    return true;
  }
  std::string path;
  if (const json* target = walk.follow(schema, path)) {
    const bool listed = collect_texts(*target, walk, null, out);
    walk.refs.erase(path);
    return listed;
  }
  if (const auto type = schema.find("type"); type != schema.end() && named_types(*type) == kNull) return add(nullptr), true;
  return false;
}

// Whether the schema of `key` of `function` lists `text` among its values.
bool lists_text(const std::string& text, const std::string& function, const std::string& key, const json& tools) {
  const json* root = nullptr;
  const json* schema = parameter_schema(function, key, tools, root);
  if (schema == nullptr) return false;
  SchemaWalk walk(*root);
  std::vector<std::string> texts;
  return collect_texts(*schema, walk, true, texts) && std::ranges::find(texts, text) != texts.end();
}

// TextForm's length bounds: the minLength / maxLength of the one schema that says what the string is - this one,
// or the one its "$ref", its "allOf" of one or the only string among its "anyOf" / "oneOf" branches leads to.
void string_bounds(const json& schema, SchemaWalk& walk, TextForm& form) {
  if (!schema.is_object() || --walk.left < 0) return;
  const auto bound = [&schema](const char* key, uint32_t& to) {
    const auto it = schema.find(key);
    if (it == schema.end() || !it->is_number_integer() || it->get<int64_t>() < 0) return false;
    to = static_cast<uint32_t>(std::min<int64_t>(it->get<int64_t>(), UINT32_MAX));
    return true;
  };
  const bool min = bound("minLength", form.min_chars), max = bound("maxLength", form.max_chars);
  if (min || max) return;
  for (const char* key : {"anyOf", "oneOf"}) {
    const auto branches = schema.find(key);
    if (branches == schema.end() || !branches->is_array()) continue;
    const json* string = nullptr;
    size_t strings = 0;
    for (const json& branch : *branches) {
      SchemaWalk inner(walk.root);
      if (allowed_types(branch, inner) & kString) {
        string = &branch;
        ++strings;
      }
    }
    if (strings == 1) string_bounds(*string, walk, form);
    return;
  }
  if (const auto all = schema.find("allOf"); all != schema.end() && all->is_array() && all->size() == 1)
    return string_bounds((*all)[0], walk, form);
  std::string path;
  if (const json* target = walk.follow(schema, path)) {
    string_bounds(*target, walk, form);
    walk.refs.erase(path);
  }
}

// "<tool_call>" + whitespace + "<function=" at `at`.
bool opens_call(const std::string& s, size_t at) {
  if (!starts_at(s, at, kCallBegin)) return false;
  at += std::char_traits<char>::length(kCallBegin);
  while (at < s.size() && is_ws(s[at])) ++at;
  return starts_at(s, at, kFunction);
}

// "</tool_call>" at `at`, after "</function>" + whitespace.
bool closes_call(const std::string& s, size_t at) {
  if (!starts_at(s, at, kCallEnd)) return false;
  while (at > 0 && is_ws(s[at - 1])) --at;
  const size_t fe = std::char_traits<char>::length(kFunctionEnd);
  return at >= fe && starts_at(s, at - fe, kFunctionEnd);
}

// A value may quote whole calls (a file about the call format): the position past the call quoted at `at`, the calls
// inside it included; npos when no whole call starts there.
size_t quoted_call_end(const std::string& s, size_t at) {
  if (!opens_call(s, at)) return std::string::npos;
  size_t depth = 0;
  for (size_t p = at; p != std::string::npos; p = s.find('<', p + 1)) {
    if (opens_call(s, p)) ++depth;
    else if (closes_call(s, p) && --depth == 0) return p + std::char_traits<char>::length(kCallEnd);
  }
  return std::string::npos;
}

// The "</tool_call>" that closes the call whose text after "<tool_call>" is `s`: the first one outside the calls it
// quotes. npos: still open.
size_t call_close(const std::string& s) {
  if (s.find(kCallEnd) == std::string::npos) return std::string::npos;
  for (size_t p = s.find('<'); p != std::string::npos; p = s.find('<', p)) {
    if (closes_call(s, p)) return p;
    if (!opens_call(s, p)) ++p;
    else if ((p = quoted_call_end(s, p)) == std::string::npos) return p;
  }
  return std::string::npos;
}

// The request's tool `name` is declared strict.
bool strict_tool(const std::string& name, const json& tools) {
  if (!tools.is_array()) return false;
  return std::ranges::any_of(tools, [&](const json& tool) {
    if (!tool.is_object()) return false;
    const json& fn = tool.contains("function") ? tool.at("function") : tool;
    return fn.is_object() && fn.contains("name") && fn.at("name") == name && fn.contains("strict") &&
           fn.at("strict") == true;
  });
}

// A call's text after "<tool_call>" (up to "</tool_call>" or the end of generation).
// False when the function tag is incomplete.
bool parse_call(const std::string& body, const json& tools, ToolCall& call) {
  const size_t f = body.find(kFunction);
  if (f == std::string::npos) return false;
  const size_t name_at = f + std::char_traits<char>::length(kFunction);
  const size_t gt = body.find('>', name_at);
  if (gt == std::string::npos) return false;
  const std::string name = body.substr(name_at, gt - name_at);
  if (name.find('\n') != std::string::npos || trim(name).empty()) return false;
  call.name = trim(name);
  call.arguments = ojson::object();
  const bool strict = strict_tool(call.name, tools);
  size_t past = 0;
  size_t pos = gt + 1;
  size_t fend = 0;   // the first "</function>" from `pos` on
  for (;;) {
    const size_t p = body.find(kParameter, pos);
    if (p == std::string::npos) break;
    if (fend < pos) fend = body.find(kFunctionEnd, pos);
    if (fend != std::string::npos && fend < p) break;
    const size_t key_at = p + std::char_traits<char>::length(kParameter);
    const size_t kgt = body.find('>', key_at);
    if (kgt == std::string::npos) break;
    const std::string key = trim(body.substr(key_at, kgt - key_at));
    const size_t vstart = kgt + 1;
    // The value ends at the first "</parameter>" followed (after whitespace) by the next parameter, the end of the
    // function or the end of the call. A value may quote parameters, tags and all: where such a close leaves an
    // opening "<parameter=" of the value's own text without its close, the value goes on to the first one that
    // leaves every opening closed, if there is one. Any other "</parameter>" is part of the value, as is a whole
    // call the value quotes. A strict tool's value holds no line that closes a parameter (structured_output.cc), so
    // it ends at the first. The bytes read past a first close are bounded by the call's size, over all its values.
    size_t end = std::string::npos;
    size_t opens = 0;                              // the value's own "<parameter=" not closed yet
    bool pairs = !strict && past <= body.size();   // a later close may still leave the value's pairs whole
    size_t first = std::string::npos;              // the first close the call goes on after
    size_t stop = body.size();                     // where the reading stopped
    for (size_t c = body.find('<', vstart); c != std::string::npos; c = body.find('<', c)) {
      if (const size_t q = quoted_call_end(body, c); q != std::string::npos) {
        c = q;
        continue;
      }
      if (!starts_at(body, c, kParameterEnd)) {
        if (pairs && starts_at(body, c, kParameter)) ++opens;
        ++c;
        continue;
      }
      size_t after = c + std::char_traits<char>::length(kParameterEnd);
      while (after < body.size() && is_ws(body[after])) ++after;
      const bool ends =
          after == body.size() || starts_at(body, after, kParameter) || starts_at(body, after, kFunctionEnd);
      if (ends && (end == std::string::npos || opens == 0)) end = c;
      if (first == std::string::npos) first = end;
      if (opens > 0) --opens;
      else pairs = false;   // this close has no opening in the value
      if (end != std::string::npos && !pairs) {
        stop = c;
        break;
      }
      ++c;
    }
    if (first != std::string::npos) past += stop - first;
    if (end == std::string::npos) break;  // cut mid-value: dropped
    std::string value = body.substr(vstart, end - vstart);
    if (!value.empty() && value.front() == '\n') value.erase(0, 1);
    if (!value.empty() && value.back() == '\n') value.pop_back();
    call.arguments[key] = convert_value(value, call.name, key, tools);
    pos = end + std::char_traits<char>::length(kParameterEnd);
  }
  return true;
}

}  // namespace

bool json_nests_past(std::string_view text, size_t depth) {
  size_t open = 0;
  bool in_string = false, escaped = false;
  for (const char c : text) {
    if (in_string) {
      if (escaped) escaped = false;
      else if (c == '\\') escaped = true;
      else if (c == '"') in_string = false;
    } else if (c == '"') {
      in_string = true;
    } else if (c == '[' || c == '{') {
      if (++open > depth) return true;
    } else if ((c == ']' || c == '}') && open > 0) {
      --open;
    }
  }
  return false;
}

// How the text a model wrote for a parameter becomes its JSON value. The Qwen XML and Muse call formats write every
// value as bare text, so "123" may be the string or the number and only the tool's schema can tell. By the types the
// schema allows, in whatever form it says so:
//   - a string only: the text as written - null, true, 123 and JSON included;
//   - a string or null: exactly `null` is null, everything else the text as written;
//   - a string beside other types, or nothing said about the type (no such tool or parameter, no keyword that types
//     it): the text's JSON value when the text is one whole value of a type the schema allows - a number, a boolean,
//     null, an array, an object, and a string in quotes without them - else the text as written. Beside "integer"
//     without "number" only an integer written as one is a number: 1.10 and 1e5 stay the text;
//   - no string: the text's JSON value when it parses, Python's True / False where a boolean is allowed and None
//     where null is, else the text as it is, for the client's own validation to name.
// Python's None, which models write for an absent Optional[...], is null wherever the schema types the parameter and
// allows null, unless it lists that very text.
// The grammar of a strict tool writes a parameter the same way (text_form: raw text for the first two, a JSON
// literal for the others). An integer keeps its digits whatever its length (server/json_exact.h).
ojson convert_value(const std::string& value, const std::string& function, const std::string& key,
                    const json& tools) {
  const unsigned allowed = parameter_types(function, key, tools);
  if (allowed == kString) return value;
  if (value == "None" && (allowed & kNull) && allowed != kAny && !lists_text(value, function, key, tools)) return nullptr;
  if (allowed == (kString | kNull)) return value == "null" ? ojson(nullptr) : ojson(value);
  if (json_nests_past(value)) return value;   // too deep to hold as a JSON value: the text
  ojson parsed = parse_exact(value);
  if (allowed & kString) return !parsed.is_discarded() && (type_of_value(parsed) & allowed) ? parsed : ojson(value);
  if (!parsed.is_discarded()) return parsed;
  const std::string word = trim(value);
  if ((allowed & kBoolean) && (word == "True" || word == "False")) return word == "True";
  if ((allowed & kNull) && word == "None") return nullptr;
  return value;
}

int schema_string_type(const std::string& function, const std::string& key, const json& tools) {
  const unsigned allowed = parameter_types(function, key, tools);
  return allowed == kAny ? -1 : string_only(allowed) ? 1 : 0;
}

std::optional<TextForm> text_form(const json& schema, const json& root) {
  SchemaWalk types(root);
  const unsigned allowed = allowed_types(schema, types);
  if (!string_only(allowed)) return std::nullopt;
  TextForm form;
  form.null = (allowed & kNull) != 0;
  SchemaWalk values(root);
  std::vector<std::string> texts;
  if (collect_texts(schema, values, form.null, texts)) form.listed = std::move(texts);
  SchemaWalk bounds(root);
  string_bounds(schema, bounds, form);
  return form;
}

bool escape_raw_controls(const std::string& text, std::string& out) {
  out.clear();
  out.reserve(text.size() + 16);
  bool in_string = false, escaped = false, changed = false;
  for (const char ch : text) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (!in_string) {
      in_string = c == '"';
      out += ch;
    } else if (escaped) {
      escaped = false;
      out += ch;   // a backslash before a raw control byte stays invalid JSON: not repaired
    } else if (c == '\\') {
      escaped = true;
      out += ch;
    } else if (c == '"') {
      in_string = false;
      out += ch;
    } else if (c < 0x20) {
      changed = true;
      switch (c) {
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default: {
          std::string u;
          u = std::format("\\u{:04x}", static_cast<unsigned>(c));
          out += u;
        }
      }
    } else {
      out += ch;
    }
  }
  return changed && !in_string;
}

namespace {

// parse_exact; when that fails, once more after escape_raw_controls' repair. Discarded when it nests past
// kMaxJsonDepth: too deep to hold as a call.
ojson parse_repaired(const std::string& text) {
  if (json_nests_past(text)) return ojson(nlohmann::detail::value_t::discarded);
  ojson j = parse_exact(text);
  std::string fixed;
  if (j.is_discarded() && escape_raw_controls(text, fixed)) j = parse_exact(fixed);
  return j;
}

}  // namespace

bool parse_json_call(const std::string& body, const json& tools, ToolCall& call) {
  const ojson j = parse_repaired(trim(body));
  if (j.is_discarded() || !j.is_object() || !j.contains("name") || !j.at("name").is_string()) return false;
  const std::string name = j.at("name").get<std::string>();
  if (name.empty() || std::any_of(name.begin(), name.end(), is_ws)) return false;
  ojson args = j.contains("arguments") ? j.at("arguments") : ojson::object();
  if (args.is_string()) args = parse_repaired(args.get<std::string>());
  if (args.is_null()) args = ojson::object();
  if (args.is_discarded() || !args.is_object()) return false;
  for (auto& [key, value] : args.items()) {
    // the value is JSON as the model wrote it: one that is no string where the schema allows a string only becomes
    // its text; a null stays null wherever the schema allows null
    const unsigned allowed = parameter_types(name, key, tools);
    if (!value.is_string() && string_only(allowed) && !(value.is_null() && (allowed & kNull))) value = dump_exact(value);
  }
  call.name = name;
  call.arguments = std::move(args);
  return true;
}

bool names_tool(const json& tools, const std::string& name, bool whole) {
  if (!tools.is_array()) return false;
  return std::ranges::any_of(tools, [&](const json& tool) {
    if (!tool.is_object()) return false;
    const json& fn = tool.contains("function") ? tool.at("function") : tool;
    if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) return false;
    const std::string known = fn.at("name").get<std::string>();
    return whole ? known == name : known.starts_with(name);
  });
}

size_t OutputParser::find_run(const std::string& text, const std::string& marker, size_t end, Run& run) const {
  if (!reads_open_calls()) return std::string::npos;
  for (size_t at = text.find(marker); at < end; at = text.find(marker, at + 1)) {
    if (text.size() - at > kMaxHeld) continue;
    run = read_run(text, at);
    if (run.kind != Run::Dead) return at;
  }
  return std::string::npos;
}

void OutputParser::emit_run(std::vector<Delta>& out, Run& run, uint64_t seed, uint32_t& index, size_t bytes) {
  for (ToolCall& call : run.calls) {
    Delta d;
    d.kind = Delta::Call;
    d.call = std::move(call);
    d.call.id = make_call_id(seed, index);
    d.index = index++;
    d.open_bytes = bytes;
    out.push_back(std::move(d));
  }
}

uint64_t new_call_seed() { return next_seed(); }

std::string make_call_id(uint64_t seed, uint32_t index) { return call_id(seed, index); }

OutputStream::OutputStream(bool thinking, json tools)
    : state_(thinking ? State::ReasoningStart : State::Body),
      tools_(std::move(tools)),
      seed_(next_seed()) {}

void OutputStream::content(std::vector<Delta>& out, const std::string& input) {
  std::string text = input;
  if (skip_ws_) {
    size_t b = 0;
    while (b < text.size() && is_ws(text[b])) ++b;
    text.erase(0, b);
    if (text.empty()) return;
    skip_ws_ = false;
  }
  if (text.empty()) return;
  if (!seg_started_) {
    // A segment's leading whitespace waits: it is dropped if a call follows directly.
    size_t b = 0;
    while (b < text.size() && is_ws(text[b])) ++b;
    held_ws_ += text.substr(0, b);
    if (b == text.size()) return;
    text = held_ws_ + text.substr(b);
    held_ws_.clear();
    seg_started_ = true;
  }
  Delta d;
  d.kind = Delta::Content;
  d.text = std::move(text);
  out.push_back(std::move(d));
}

bool OutputStream::close_call(std::vector<Delta>& out, const std::string& body, bool) {
  ToolCall call;
  if (!parse_call(body, tools_, call)) return false;
  call.id = call_id(seed_, calls_);
  Delta d;
  d.kind = Delta::Call;
  d.call = std::move(call);
  d.index = calls_++;
  out.push_back(std::move(d));
  return true;
}

// Calls exactly as the checkpoint's layout has them: between the tags only whitespace, a value up to the
// "</parameter>" that parse_call ends it at, the calls it quotes whole.
OutputParser::Run OutputStream::read_run(const std::string& s, size_t at) const {
  Run run;
  size_t p = at;
  const auto skip_ws = [&] {
    while (p < s.size() && is_ws(s[p])) ++p;
  };
  // The tag at p: Calls when it is there whole (p moves past it), Open when the text ends inside it, Dead otherwise.
  const auto tag = [&](const char* t) {
    const size_t n = std::char_traits<char>::length(t), have = std::min(n, s.size() - p);
    if (s.compare(p, have, t, have) != 0) return Run::Dead;
    if (have < n) return Run::Open;
    p += n;
    return Run::Calls;
  };
  const auto stop = [&run](Run::Kind kind) {
    run.kind = kind;
    return run;
  };
  for (;;) {
    skip_ws();
    if (p == s.size()) return stop(run.calls.empty() ? Run::Open : Run::Calls);
    if (const Run::Kind k = tag(kCallBegin); k != Run::Calls) return stop(k);
    const size_t body = p;
    skip_ws();
    if (const Run::Kind k = tag(kFunction); k != Run::Calls) return stop(k);
    const size_t gt = s.find('>', p);
    if (!names_tool(tools_, s.substr(p, gt == std::string::npos ? gt : gt - p), gt != std::string::npos))
      return stop(Run::Dead);
    if (gt == std::string::npos) return stop(Run::Open);
    p = gt + 1;
    for (;;) {   // its parameters, up to "</function>"
      skip_ws();
      Run::Kind k = tag(kParameter);
      if (k == Run::Dead) {
        if (k = tag(kFunctionEnd); k != Run::Calls) return stop(k);
        break;
      }
      if (k == Run::Open) return stop(k);
      const size_t key_end = s.find_first_of(">\n", p);
      if (key_end == std::string::npos) return stop(Run::Open);
      if (s[key_end] == '\n') return stop(Run::Dead);
      size_t depth = 0;   // the calls the value quotes that are still open
      for (size_t c = s.find('<', key_end + 1);; c = s.find('<', c + 1)) {
        if (c == std::string::npos) return stop(Run::Open);
        if (opens_call(s, c)) {
          ++depth;
        } else if (closes_call(s, c)) {
          if (depth-- == 0) return stop(Run::Dead);
        } else if (depth == 0 && starts_at(s, c, kParameterEnd)) {
          p = c + std::char_traits<char>::length(kParameterEnd);
          const size_t past = p;
          skip_ws();
          const Run::Kind next = tag(kParameter), end = next == Run::Dead ? tag(kFunctionEnd) : next;
          if (end == Run::Open) return stop(Run::Open);
          p = past;
          if (end == Run::Calls) break;
        }
      }
    }
    skip_ws();
    const size_t close = p;
    if (const Run::Kind k = tag(kCallEnd); k != Run::Calls) return stop(k);
    ToolCall call;
    if (!parse_call(s.substr(body, close - body), tools_, call)) return stop(Run::Dead);
    run.calls.push_back(std::move(call));
  }
}

void OutputStream::run(std::vector<Delta>& out, bool final, bool eos) {
  const auto emit_reasoning = [&out](std::string text) {
    if (text.empty()) return;
    Delta d;
    d.kind = Delta::Reasoning;
    d.text = std::move(text);
    out.push_back(std::move(d));
  };
  for (;;) {
    switch (state_) {
      case State::ReasoningStart:
        if (buf_.empty()) {
          if (final) state_ = State::Reasoning;
          else return;
          continue;
        }
        if (buf_.front() == '\n') buf_.erase(0, 1);
        state_ = State::Reasoning;
        continue;
      case State::Reasoning: {
        const size_t i = buf_.find(kThinkEnd);
        if (i != std::string::npos) {
          emit_reasoning(rtrim(held_ws_ + buf_.substr(0, i)));
          held_ws_.clear();
          buf_.erase(0, i + std::char_traits<char>::length(kThinkEnd));
          state_ = State::Body;
          skip_ws_ = true;
          continue;
        }
        Run calls;
        const size_t m = find_run(buf_, kCallBegin, buf_.size(), calls);
        if (final && eos && m != std::string::npos && calls.kind == Run::Calls) {
          emit_reasoning(rtrim(held_ws_ + buf_.substr(0, m)));
          held_ws_.clear();
          emit_run(out, calls, seed_, calls_, buf_.size() - m);
          buf_.clear();
          state_ = State::Body;
          return;
        }
        if (final) {
          emit_reasoning(rtrim(held_ws_ + buf_));
          held_ws_.clear();
          buf_.clear();
          return;
        }
        const size_t keep = m != std::string::npos ? buf_.size() - m
                                                   : std::max(tag_prefix_suffix(buf_, kThinkEnd),
                                                              reads_open_calls() ? tag_prefix_suffix(buf_, kCallBegin) : 0);
        const std::string safe = buf_.substr(0, buf_.size() - keep);
        buf_.erase(0, safe.size());
        const std::string part = rtrim(safe);
        if (part.empty()) {
          held_ws_ += safe;
        } else {
          emit_reasoning(held_ws_ + part);
          held_ws_ = safe.substr(part.size());
        }
        return;
      }
      case State::Body: {
        const size_t i = parse_calls_ ? buf_.find(kCallBegin) : std::string::npos;
        if (i != std::string::npos) {
          content(out, buf_.substr(0, i));
          held_ws_.clear();
          seg_started_ = false;
          buf_.erase(0, i + std::char_traits<char>::length(kCallBegin));
          state_ = State::Call;
          continue;
        }
        if (final) {
          content(out, buf_);
          buf_.clear();
          // Whitespace alone: kept only for a text with no calls at all.
          if (!held_ws_.empty() && calls_ == 0 && !skip_ws_) {
            Delta d;
            d.kind = Delta::Content;
            d.text = held_ws_;
            out.push_back(std::move(d));
          }
          held_ws_.clear();
          return;
        }
        const size_t keep = parse_calls_ ? tag_prefix_suffix(buf_, kCallBegin) : 0;
        content(out, buf_.substr(0, buf_.size() - keep));
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      case State::Call: {
        // Closed by "</function>" + whitespace + "</tool_call>" outside a quoted call.
        size_t j = call_close(buf_);
        // A value that quotes only a call's opening took the real close for the quoted call's: the text ends on a
        // close, and the first one is the call's.
        if (final && j == std::string::npos) {
          const std::string all = rtrim(buf_);
          if (all.ends_with(kCallEnd) && closes_call(all, all.rfind(kCallEnd)))
            for (j = buf_.find(kCallEnd); !closes_call(buf_, j);) j = buf_.find(kCallEnd, j + 1);
        }
        if (j != std::string::npos) {
          const size_t past = j + std::char_traits<char>::length(kCallEnd);
          if (!close_call(out, buf_.substr(0, j), true)) content(out, std::string(kCallBegin) + buf_.substr(0, past));
          buf_.erase(0, past);
          state_ = State::Body;
          skip_ws_ = true;
          seg_started_ = false;
          continue;
        }
        if (final) {
          if (drop_cut_calls_) {
            // only a call whose </function> closed is complete; a cut one is dropped and stripped. A closed block
            // that holds no <function=...> at all is not a call: it stays content, as in the Qwen stream.
            const std::string tail = rtrim(buf_);
            const size_t fe = std::char_traits<char>::length(kFunctionEnd);
            if (tail.size() >= fe && tail.compare(tail.size() - fe, fe, kFunctionEnd) == 0) {
              if (!close_call(out, buf_, true)) content(out, std::string(kCallBegin) + buf_);
            } else if (buf_.find(kFunction) == std::string::npos && buf_.find(kCallEnd) != std::string::npos) {
              content(out, std::string(kCallBegin) + buf_);
            }
          } else if (!close_call(out, buf_, true)) {
            content(out, std::string(kCallBegin) + buf_);
          }
          buf_.clear();
          state_ = State::Body;
          return;
        }
        return;
      }
    }
  }
}

std::vector<Delta> OutputStream::push(const std::string& piece) {
  std::vector<Delta> out;
  buf_ += piece;
  run(out, false, false);
  return out;
}

std::vector<Delta> OutputStream::finish(bool eos) {
  std::vector<Delta> out;
  run(out, true, eos);
  return out;
}

size_t tag_prefix_suffix(const std::string& s, const std::string& tag) {
  const size_t max = std::min(s.size(), tag.size() - 1);
  for (size_t n = max; n > 0; --n) {
    if (s.compare(s.size() - n, n, tag, 0, n) == 0) return n;
  }
  return 0;
}

ParsedOutput fold_output(OutputParser& stream, const std::string& text) {
  std::vector<Delta> deltas = stream.push(text);
  std::vector<Delta> tail = stream.finish();
  deltas.insert(deltas.end(), std::make_move_iterator(tail.begin()),
                std::make_move_iterator(tail.end()));
  ParsedOutput out;
  for (Delta& d : deltas) {
    if (d.kind == Delta::Reasoning) out.reasoning += d.text;
    else if (d.kind == Delta::Content) out.content += d.text;
    else out.tool_calls.push_back(std::move(d.call));
  }
  return out;
}

ParsedOutput parse_output(const std::string& text, bool thinking, const json& tools) {
  OutputStream stream(thinking, tools);
  return fold_output(stream, text);
}

}  // namespace server
