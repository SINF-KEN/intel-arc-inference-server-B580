#include "server/structured_output.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <print>
#include <set>
#include <tuple>

#include "server/toolcall.h"

namespace server {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
using grammar::ByteSet;
using grammar::Elem;
using grammar::Grammar;

constexpr uint32_t kInf = UINT32_MAX;
// The longest bounded repetition built out (minLength, maxItems, ...): a larger bound in a strict schema is refused, in
// one that is not strict it is read as no bound.
constexpr uint32_t kMaxBound = 10000;
// A strict tool's raw text parameter (Qwen XML) with a length limit takes a rule for every character and every byte
// of the text that closes it, shared by a tool's parameters of the same limits: limits up to this many characters are
// enforced, while the grammar is below kRawRules.
constexpr uint32_t kRawBound = 1024;
constexpr size_t kRawRules = 100000;
// A schema from a client is bounded, strict or not. Schemas inside schemas, a "$ref"'s target inside the schema that
// names it, are read this deep on the call stack.
constexpr uint32_t kMaxDepth = 512;
// The size of the grammar: its rules (a string or array with an upper bound costs one a character or item, strings of
// the same bounds share theirs) and the elements of their alternatives (a string's lower bound costs one a character).
constexpr size_t kMaxRules = 250000;
constexpr size_t kMaxElements = 2000000;
// The values, branches or members a schema may let the answer choose from at one place: each is an open stack of the
// matcher, which keeps no state of more than kMaxStacks (the room left is for what may stand beside the value).
constexpr size_t kMaxChoices = grammar::Matcher::kMaxStacks - 1024;

// Keywords that constrain a value which the grammar does not enforce.
const std::set<std::string> kUnsupported = {
    "pattern", "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "patternProperties", "propertyNames", "minProperties", "maxProperties", "uniqueItems", "contains", "minContains",
    "maxContains", "not", "if", "then", "else", "dependentRequired", "dependentSchemas", "dependencies",
    "unevaluatedProperties", "unevaluatedItems", "contentEncoding", "contentMediaType", "contentSchema", "oneOf",
    "$dynamicRef", "$recursiveRef"};

ByteSet range(unsigned lo, unsigned hi) {
  ByteSet s;
  for (unsigned b = lo; b <= hi; ++b) s.set(b);
  return s;
}

// The JSON pieces and the schema compiler over one grammar.
class Compiler {
 public:
  Compiler(Grammar& g, const ojson& root, bool strict, std::string where)
      : g_(g), root_(root), strict_(strict), where_(std::move(where)) {}

  uint32_t value(const ojson& s, const std::string& at);
  uint32_t any_value();
  uint32_t any_object();
  // `item` min..max times (max kInf: no bound), each after the first preceded by `sep`
  uint32_t repeat(const std::vector<Elem>& item, uint32_t min, uint32_t max, const std::vector<Elem>& sep);
  uint32_t ws();
  uint32_t ws_bounded(uint32_t n);   // [ \t\n\r]{0,n}
  uint32_t literal_alts(const std::vector<std::string>& texts);
  // Bytes up to and including `stop` (which they never hold before it).
  uint32_t until(const std::string& stop);
  // The same, the text before `stop` being `min`..`max` characters (max kInf: no upper bound); kNoRule where that would
  // take the grammar past kRawRules.
  uint32_t until_bounded(const std::string& stop, uint32_t min, uint32_t max);
  [[noreturn]] void refuse(const std::string& at, const std::string& what) const {
    throw SchemaError(where_ + (at.empty() ? "" : at) + ": " + what);
  }
  bool strict() const { return strict_; }
  // A strict schema's keyword the grammar does not enforce: refused; read past otherwise.
  void unsupported(const std::string& at, const std::string& keyword) const {
    if (strict_)
      refuse(at, "\"" + keyword + "\" is not enforced by structured output (a strict schema may use type, properties, "
                 "required, additionalProperties, items, prefixItems, minItems, maxItems, minLength, maxLength, enum, "
                 "const, anyOf, $ref and $defs)");
  }
  // minLength / minItems (`upper` false, default 0) and maxLength / maxItems (`upper`, default no bound)
  uint32_t bound(const ojson& s, const char* key, bool upper, const std::string& at) const {
    const auto it = s.find(key);
    if (it == s.end()) return upper ? kInf : 0;
    if (!it->is_number_integer() || it->get<int64_t>() < 0) refuse(at, std::string("\"") + key + "\" must be a non-negative integer");
    const int64_t v = it->get<int64_t>();
    if (v > kMaxBound) {
      if (strict_) refuse(at, std::string("\"") + key + "\" above " + std::to_string(kMaxBound) + " is not enforced");
      return upper ? kInf : kMaxBound;
    }
    return static_cast<uint32_t>(v);
  }

 private:
  uint32_t build(const ojson& s, const std::string& at);   // value() inside its limits
  void choices(size_t n, const std::string& at, const char* what) const {
    if (n > kMaxChoices)
      refuse(at, std::string("\"") + what + "\" holds more than " + std::to_string(kMaxChoices) + " entries");
  }
  uint32_t string_rule(uint32_t min, uint32_t max);
  uint32_t chr();
  uint32_t number();
  uint32_t integer();
  uint32_t object(const ojson& s, const std::string& at);
  uint32_t array(const ojson& s, const std::string& at);
  uint32_t typed(const std::string& type, const ojson& s, const std::string& at);
  uint32_t ref(const std::string& ref, const std::string& at);
  uint32_t opt_chain(const std::vector<Elem>& later, uint32_t count);

  Grammar& g_;
  const ojson& root_;
  bool strict_;
  std::string where_;
  uint32_t depth_ = 0;   // the schemas value() is inside of
  uint32_t ws_ = Grammar::kNoRule, chr_ = Grammar::kNoRule, number_ = Grammar::kNoRule,
           integer_ = Grammar::kNoRule, any_ = Grammar::kNoRule, any_object_ = Grammar::kNoRule;
  std::map<std::string, uint32_t> refs_;
  std::map<std::pair<uint32_t, uint32_t>, uint32_t> strings_;   // by (minLength, maxLength)
  std::map<std::tuple<std::string, uint32_t, uint32_t>, uint32_t> raw_;   // until_bounded's, by its arguments
  std::map<uint32_t, uint32_t> ws_n_;
};

uint32_t Compiler::ws() {
  if (ws_ != Grammar::kNoRule) return ws_;
  // "", a space, or a newline and up to 40 spaces or tabs of indent (llama.cpp's bounded space rule)
  const uint32_t indent = repeat({g_.bytes(ByteSet().set(' ').set('\t'))}, 0, 40, {});
  ws_ = g_.add_rule();
  g_.alt(ws_, {});
  g_.alt(ws_, {g_.byte(' ')});
  g_.alt(ws_, {g_.byte('\n'), Grammar::ref(indent)});
  return ws_;
}

uint32_t Compiler::ws_bounded(uint32_t n) {
  if (const auto it = ws_n_.find(n); it != ws_n_.end()) return it->second;
  ByteSet s;
  s.set(' ').set('\t').set('\n').set('\r');
  const uint32_t r = repeat({g_.bytes(s)}, 0, n, {});
  ws_n_[n] = r;
  return r;
}

uint32_t Compiler::opt_chain(const std::vector<Elem>& later, uint32_t count) {
  if (count == kInf) {   // later*
    const uint32_t star = g_.add_rule();
    std::vector<Elem> loop = later;
    loop.push_back(Grammar::ref(star));
    g_.alt(star, loop);
    g_.alt(star, {});
    return star;
  }
  uint32_t prev = g_.seq({});   // nothing more
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t r = g_.add_rule();
    std::vector<Elem> one = later;
    one.push_back(Grammar::ref(prev));
    g_.alt(r, one);
    g_.alt(r, {});
    prev = r;
  }
  return prev;
}

uint32_t Compiler::repeat(const std::vector<Elem>& item, uint32_t min, uint32_t max, const std::vector<Elem>& sep) {
  if (max == 0) return g_.seq({});
  std::vector<Elem> later = sep;
  later.insert(later.end(), item.begin(), item.end());
  const uint32_t rest = opt_chain(later, max == kInf ? kInf : max - std::max<uint32_t>(min, 1));
  std::vector<Elem> first = item;
  for (uint32_t i = 1; i < min; ++i) first.insert(first.end(), later.begin(), later.end());
  first.push_back(Grammar::ref(rest));
  const uint32_t r = g_.add_rule();
  g_.alt(r, first);
  if (min == 0) g_.alt(r, {});
  return r;
}

uint32_t Compiler::chr() {
  if (chr_ != Grammar::kNoRule) return chr_;
  ByteSet plain = range(0x20, 0x7F);
  plain.reset('"').reset('\\');
  const Elem hex = g_.bytes(range('0', '9') | range('a', 'f') | range('A', 'F'));
  const Elem cont = g_.bytes(range(0x80, 0xBF));
  ByteSet esc;
  for (const char c : std::string("\"\\/bfnrt")) esc.set(static_cast<unsigned char>(c));
  chr_ = g_.add_rule();
  g_.alt(chr_, {g_.bytes(plain)});
  g_.alt(chr_, {g_.byte('\\'), g_.bytes(esc)});
  g_.alt(chr_, {g_.byte('\\'), g_.byte('u'), hex, hex, hex, hex});
  // one UTF-8 character of 2, 3 or 4 bytes (a character counts once for minLength / maxLength)
  g_.alt(chr_, {g_.bytes(range(0xC2, 0xDF)), cont});
  g_.alt(chr_, {g_.bytes(range(0xE0, 0xEF)), cont, cont});
  g_.alt(chr_, {g_.bytes(range(0xF0, 0xF4)), cont, cont, cont});
  return chr_;
}

uint32_t Compiler::string_rule(uint32_t min, uint32_t max) {
  if (const auto it = strings_.find({min, max}); it != strings_.end()) return it->second;
  const uint32_t chars = repeat({Grammar::ref(chr())}, min, max, {});
  const uint32_t r = g_.seq({g_.byte('"'), Grammar::ref(chars), g_.byte('"')});
  strings_[{min, max}] = r;
  return r;
}

uint32_t Compiler::integer() {
  if (integer_ != Grammar::kNoRule) return integer_;
  const uint32_t digits = repeat({g_.bytes(range('0', '9'))}, 0, 19, {});
  const uint32_t body = g_.add_rule();
  g_.alt(body, {g_.byte('0')});
  g_.alt(body, {g_.bytes(range('1', '9')), Grammar::ref(digits)});
  integer_ = g_.add_rule();
  g_.alt(integer_, {Grammar::ref(body)});
  g_.alt(integer_, {g_.byte('-'), Grammar::ref(body)});
  return integer_;
}

uint32_t Compiler::number() {
  if (number_ != Grammar::kNoRule) return number_;
  const uint32_t frac_digits = repeat({g_.bytes(range('0', '9'))}, 1, 20, {});
  const uint32_t frac = g_.add_rule();
  g_.alt(frac, {});
  g_.alt(frac, {g_.byte('.'), Grammar::ref(frac_digits)});
  const uint32_t exp_digits = repeat({g_.bytes(range('0', '9'))}, 1, 3, {});
  const uint32_t sign = g_.add_rule();
  g_.alt(sign, {});
  g_.alt(sign, {g_.bytes(ByteSet().set('+').set('-'))});
  const uint32_t exp = g_.add_rule();
  g_.alt(exp, {});
  g_.alt(exp, {g_.bytes(ByteSet().set('e').set('E')), Grammar::ref(sign), Grammar::ref(exp_digits)});
  number_ = g_.seq({Grammar::ref(integer()), Grammar::ref(frac), Grammar::ref(exp)});
  return number_;
}

uint32_t Compiler::literal_alts(const std::vector<std::string>& texts) {
  const uint32_t r = g_.add_rule();
  for (const std::string& t : texts) g_.alt(r, g_.lit(t));
  return r;
}

uint32_t Compiler::until(const std::string& stop) {
  // KMP over `stop`: rule k = `k` of its bytes matched; the stop's distinct bytes step on, any other byte back to 0
  const size_t m = stop.size();
  std::vector<size_t> fail(m + 1, 0);
  for (size_t i = 1, k = 0; i < m; ++i) {
    while (k > 0 && stop[i] != stop[k]) k = fail[k];
    if (stop[i] == stop[k]) ++k;
    fail[i + 1] = k;
  }
  const auto delta = [&](size_t k, char c) {
    while (k > 0 && (k == m || stop[k] != c)) k = fail[k];
    return stop[k] == c ? k + 1 : 0;
  };
  ByteSet in_stop;
  for (const char c : stop) in_stop.set(static_cast<unsigned char>(c));
  std::vector<uint32_t> rules(m);
  for (size_t k = 0; k < m; ++k) rules[k] = g_.add_rule();
  for (size_t k = 0; k < m; ++k) {
    g_.alt(rules[k], {g_.bytes(~in_stop), Grammar::ref(rules[0])});
    for (size_t b = 0; b < 256; ++b) {
      if (!in_stop.test(b)) continue;
      const size_t next = delta(k, static_cast<char>(b));
      if (next == m) g_.alt(rules[k], {g_.byte(static_cast<unsigned char>(b))});
      else g_.alt(rules[k], {g_.byte(static_cast<unsigned char>(b)), Grammar::ref(rules[next])});
    }
  }
  return rules[0];
}

uint32_t Compiler::until_bounded(const std::string& stop, uint32_t min, uint32_t max) {
  if (const auto it = raw_.find({stop, min, max}); it != raw_.end()) return it->second;
  // until()'s KMP over `stop`, with the characters counted: rule (i, k) is `i` characters read (past `top` they are
  // no longer counted), the last `k` of them the stop's first k bytes - text only if the stop does not follow, so the
  // text so far is i - k characters and, once the stop is whole, i - m. A character is one UTF-8 character.
  const size_t m = stop.size();
  std::vector<size_t> fail(m + 1, 0);
  for (size_t i = 1, k = 0; i < m; ++i) {
    while (k > 0 && stop[i] != stop[k]) k = fail[k];
    if (stop[i] == stop[k]) ++k;
    fail[i + 1] = k;
  }
  const auto delta = [&](size_t k, char c) {
    while (k > 0 && (k == m || stop[k] != c)) k = fail[k];
    return stop[k] == c ? k + 1 : 0;
  };
  const uint32_t top = (max == kInf ? min : max) + static_cast<uint32_t>(m);
  if (g_.rules() + (m + 1) * (size_t(top) + 1) > kRawRules) return Grammar::kNoRule;
  std::map<std::pair<uint32_t, size_t>, uint32_t> rules;
  std::vector<std::pair<uint32_t, size_t>> todo;
  const auto rule = [&](uint32_t i, size_t k) {
    const auto [it, fresh] = rules.try_emplace({i, k}, 0);
    if (fresh) {
      it->second = g_.add_rule();
      todo.emplace_back(i, k);
    }
    return it->second;
  };
  const uint32_t first = rule(0, 0);
  const Elem cont = g_.bytes(range(0x80, 0xBF));
  while (!todo.empty()) {
    const auto [i, k] = todo.back();
    todo.pop_back();
    const uint32_t r = rules.at({i, k});
    const uint32_t read = std::min(i + 1, top);
    const auto fits = [&](size_t pending) { return max == kInf || read - pending <= max; };   // the text so far
    // (a state that can neither end - its text is short of `min` - nor take its pending bytes as text - they would
    // pass `max` - is not opened)
    const auto open = [&](size_t pending) {
      return fits(pending) && (read - pending >= min || max == kInf || read <= max);
    };
    // the ASCII bytes by the stop's state each leads to
    std::map<size_t, ByteSet> by_next;
    for (int b = 0; b < 0x80; ++b) by_next[delta(k, static_cast<char>(b))].set(static_cast<size_t>(b));
    for (const auto& [next, set] : by_next) {
      if (next == m) {
        if (read >= m + min && fits(m)) g_.alt(r, {g_.bytes(set)});
      } else if (open(next)) {
        g_.alt(r, {g_.bytes(set), Grammar::ref(rule(read, next))});
      }
    }
    if (!open(0)) continue;
    const Elem on = Grammar::ref(rule(read, 0));
    g_.alt(r, {g_.bytes(range(0xC2, 0xDF)), cont, on});
    g_.alt(r, {g_.bytes(range(0xE0, 0xEF)), cont, cont, on});
    g_.alt(r, {g_.bytes(range(0xF0, 0xF4)), cont, cont, cont, on});
  }
  raw_[{stop, min, max}] = first;
  return first;
}

uint32_t Compiler::any_value() {
  if (any_ != Grammar::kNoRule) return any_;
  any_ = g_.add_rule();
  const uint32_t arr = g_.add_rule();
  const uint32_t items = repeat({Grammar::ref(any_)}, 0, kInf, {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())});
  g_.alt(arr, {g_.byte('['), Grammar::ref(ws()), Grammar::ref(items), Grammar::ref(ws()), g_.byte(']')});
  g_.alt(any_, {Grammar::ref(any_object())});
  g_.alt(any_, {Grammar::ref(arr)});
  g_.alt(any_, {Grammar::ref(string_rule(0, kInf))});
  g_.alt(any_, {Grammar::ref(number())});
  g_.alt(any_, g_.lit("true"));
  g_.alt(any_, g_.lit("false"));
  g_.alt(any_, g_.lit("null"));
  return any_;
}

uint32_t Compiler::any_object() {
  if (any_object_ != Grammar::kNoRule) return any_object_;
  any_object_ = g_.add_rule();
  const uint32_t member = g_.seq({Grammar::ref(string_rule(0, kInf)), Grammar::ref(ws()), g_.byte(':'),
                                  Grammar::ref(ws()), Grammar::ref(any_value())});
  const uint32_t members =
      repeat({Grammar::ref(member)}, 0, kInf, {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())});
  g_.alt(any_object_, {g_.byte('{'), Grammar::ref(ws()), Grammar::ref(members), Grammar::ref(ws()), g_.byte('}')});
  return any_object_;
}

uint32_t Compiler::ref(const std::string& r, const std::string& at) {
  if (const auto it = refs_.find(r); it != refs_.end()) return it->second;
  if (r.empty() || r[0] != '#') refuse(at, "\"$ref\" " + r + " is not a pointer into the schema");
  const ojson* target = nullptr;
  try {
    target = &root_.at(nlohmann::ordered_json::json_pointer(r.substr(1)));
  } catch (const std::exception&) {
    refuse(at, "\"$ref\" " + r + " points at nothing in the schema");
  }
  // the rule is named before it is built: a schema that refers to itself refers to this rule
  const uint32_t rule = g_.add_rule();
  refs_[r] = rule;
  g_.alt(rule, {Grammar::ref(value(*target, r.substr(1)))});
  return rule;
}

uint32_t Compiler::value(const ojson& s, const std::string& at) {
  struct Inside {
    explicit Inside(uint32_t& d) : depth(d) { ++depth; }
    ~Inside() { --depth; }
    uint32_t& depth;
  } inside(depth_);
  if (depth_ > kMaxDepth) refuse(at, "the schema nests more than " + std::to_string(kMaxDepth) + " schemas deep");
  const uint32_t rule = build(s, at);
  if (g_.rules() > kMaxRules || g_.elements() > kMaxElements)
    refuse(at, "the schema is too large: its grammar has more than " + std::to_string(kMaxRules) + " rules or " +
               std::to_string(kMaxElements) + " elements (a bounded string or array takes one for each character or "
               "item of its bounds)");
  return rule;
}

uint32_t Compiler::build(const ojson& s, const std::string& at) {
  if (s.is_boolean()) {
    if (!s.get<bool>()) {
      if (strict_) refuse(at, "the schema false allows no value");
    }
    return any_value();
  }
  if (!s.is_object()) refuse(at, "a schema must be an object or a boolean");
  for (const auto& [key, v] : s.items())
    if (kUnsupported.contains(key)) {
      unsupported(at, key);
      if (key == "oneOf" && v.is_array()) {   // not strict: read as anyOf
        choices(v.size(), at, "oneOf");
        const uint32_t r = g_.add_rule();
        for (size_t i = 0; i < v.size(); ++i) g_.alt(r, {Grammar::ref(value(v[i], at + "/oneOf/" + std::to_string(i)))});
        return r;
      }
    }
  if (const auto it = s.find("$ref"); it != s.end()) {
    if (!it->is_string()) refuse(at, "\"$ref\" must be a string");
    return ref(it->get<std::string>(), at);
  }
  if (const auto it = s.find("const"); it != s.end()) return literal_alts({it->dump()});
  if (const auto it = s.find("enum"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"enum\" must be a non-empty array");
    choices(it->size(), at, "enum");
    std::vector<std::string> texts;
    for (const ojson& v : *it) texts.push_back(v.dump());
    return literal_alts(texts);
  }
  if (const auto it = s.find("anyOf"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"anyOf\" must be a non-empty array");
    choices(it->size(), at, "anyOf");
    const uint32_t r = g_.add_rule();
    for (size_t i = 0; i < it->size(); ++i)
      g_.alt(r, {Grammar::ref(value((*it)[i], at + "/anyOf/" + std::to_string(i)))});
    return r;
  }
  if (const auto it = s.find("allOf"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"allOf\" must be a non-empty array");
    if (it->size() == 1) return value((*it)[0], at + "/allOf/0");
    unsupported(at, "allOf");   // of more than one schema
    return any_value();
  }
  std::vector<std::string> types;
  if (const auto it = s.find("type"); it != s.end()) {
    if (it->is_string()) types.push_back(it->get<std::string>());
    else if (it->is_array())
      for (const ojson& t : *it) {
        if (!t.is_string()) refuse(at, "\"type\" must be a string or a list of strings");
        types.push_back(t.get<std::string>());
      }
    else refuse(at, "\"type\" must be a string or a list of strings");
  } else if (s.contains("properties") || s.contains("additionalProperties") || s.contains("required")) {
    types.push_back("object");
  } else if (s.contains("items") || s.contains("prefixItems") || s.contains("minItems") || s.contains("maxItems")) {
    types.push_back("array");
  } else if (s.contains("minLength") || s.contains("maxLength")) {
    types.push_back("string");
  }
  if (s.value("nullable", false) && std::ranges::find(types, std::string("null")) == types.end() && !types.empty())
    types.push_back("null");
  if (types.empty()) return any_value();
  if (types.size() == 1) return typed(types[0], s, at);
  const uint32_t r = g_.add_rule();
  for (const std::string& t : types) g_.alt(r, {Grammar::ref(typed(t, s, at))});
  return r;
}

uint32_t Compiler::typed(const std::string& type, const ojson& s, const std::string& at) {
  if (type == "string") return string_rule(bound(s, "minLength", false, at), bound(s, "maxLength", true, at));
  if (type == "number") return number();
  if (type == "integer") return integer();
  if (type == "boolean") return literal_alts({"true", "false"});
  if (type == "null") return literal_alts({"null"});
  if (type == "object") return object(s, at);
  if (type == "array") return array(s, at);
  refuse(at, "unknown type \"" + type + "\"");
}

uint32_t Compiler::object(const ojson& s, const std::string& at) {
  struct Member {
    std::string key;
    uint32_t value;
    bool required;
  };
  std::set<std::string> required;
  if (const auto it = s.find("required"); it != s.end()) {
    if (!it->is_array()) refuse(at, "\"required\" must be an array of strings");
    for (const ojson& k : *it) {
      if (!k.is_string()) refuse(at, "\"required\" must be an array of strings");
      required.insert(k.get<std::string>());
    }
  }
  std::vector<Member> members;
  if (const auto it = s.find("properties"); it != s.end()) {
    if (!it->is_object()) refuse(at, "\"properties\" must be an object");
    choices(it->size(), at, "properties");
    for (const auto& [key, sub] : it->items())
      members.push_back({key, value(sub, at + "/properties/" + key), required.contains(key)});
  }
  for (const std::string& k : required)   // named as required but given no schema: any value
    if (std::ranges::none_of(members, [&](const Member& m) { return m.key == k; }))
      members.push_back({k, any_value(), true});
  // the members beside the properties: none, any, or values of a schema
  uint32_t extra = Grammar::kNoRule;
  if (const auto it = s.find("additionalProperties"); it != s.end()) {
    if (it->is_boolean()) {
      if (it->get<bool>()) extra = any_value();
    } else {
      extra = value(*it, at + "/additionalProperties");
    }
  } else if (members.empty()) {
    extra = any_value();
  }
  const std::vector<Elem> sep = {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())};
  // rest[i][c]: members i.. with a separator before the first written when c (one has been written)
  std::vector<std::array<uint32_t, 2>> rest(members.size() + 1);
  for (int c = 0; c < 2; ++c) {
    const uint32_t r = g_.add_rule();
    g_.alt(r, {});
    if (extra != Grammar::kNoRule) {
      const uint32_t kv = g_.seq({Grammar::ref(string_rule(0, kInf)), Grammar::ref(ws()), g_.byte(':'),
                                  Grammar::ref(ws()), Grammar::ref(extra)});
      std::vector<Elem> one;
      if (c) one = sep;
      one.push_back(Grammar::ref(kv));
      // after the first extra member, the others each after a separator
      const uint32_t tail = opt_chain({sep[0], sep[1], sep[2], Grammar::ref(kv)}, kInf);
      one.push_back(Grammar::ref(tail));
      g_.alt(r, one);
    }
    rest[members.size()][c] = r;
  }
  for (size_t i = members.size(); i-- > 0;) {
    const Member& m = members[i];
    std::string key = ojson(m.key).dump();
    const uint32_t kv = g_.seq([&] {
      std::vector<Elem> e = g_.lit(key);
      e.push_back(Grammar::ref(ws()));
      e.push_back(g_.byte(':'));
      e.push_back(Grammar::ref(ws()));
      e.push_back(Grammar::ref(m.value));
      return e;
    }());
    for (int c = 0; c < 2; ++c) {
      const uint32_t r = g_.add_rule();
      std::vector<Elem> with;
      if (c) with = sep;
      with.push_back(Grammar::ref(kv));
      with.push_back(Grammar::ref(rest[i + 1][1]));
      g_.alt(r, with);
      if (!m.required) g_.alt(r, {Grammar::ref(rest[i + 1][c])});
      rest[i][c] = r;
    }
  }
  return g_.seq({g_.byte('{'), Grammar::ref(ws()), Grammar::ref(rest[0][0]), Grammar::ref(ws()), g_.byte('}')});
}

uint32_t Compiler::array(const ojson& s, const std::string& at) {
  std::vector<uint32_t> prefix;
  if (const auto it = s.find("prefixItems"); it != s.end()) {
    if (!it->is_array()) refuse(at, "\"prefixItems\" must be an array");
    for (size_t i = 0; i < it->size(); ++i) prefix.push_back(value((*it)[i], at + "/prefixItems/" + std::to_string(i)));
  }
  uint32_t min = bound(s, "minItems", false, at), max = bound(s, "maxItems", true, at);
  uint32_t item = Grammar::kNoRule;
  if (const auto it = s.find("items"); it != s.end()) {
    if (it->is_boolean() && !it->get<bool>()) max = std::min<uint32_t>(max, static_cast<uint32_t>(prefix.size()));
    else item = value(*it, at + "/items");
  } else {
    item = any_value();
  }
  if (item == Grammar::kNoRule && min > prefix.size()) refuse(at, "\"minItems\" is more than the items allowed");
  const std::vector<Elem> sep = {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())};
  // body: elements j.. (1-based), element j after a separator when j > 1, built from the last one back
  const uint32_t p = static_cast<uint32_t>(prefix.size());
  const uint32_t last = item == Grammar::kNoRule ? std::min(max, p) : max == kInf ? std::max({p, min, 1u}) : max;
  // past the last: nothing, or without an upper bound (sep item)*
  uint32_t body = item != Grammar::kNoRule && max == kInf
                      ? opt_chain({sep[0], sep[1], sep[2], Grammar::ref(item)}, kInf)
                      : g_.seq({});
  for (uint32_t j = last; j > 0; --j) {
    std::vector<Elem> e;
    if (j > 1) e = sep;
    e.push_back(Grammar::ref(j <= p ? prefix[j - 1] : item));
    e.push_back(Grammar::ref(body));
    body = g_.add_rule();
    g_.alt(body, e);
    if (j > min) g_.alt(body, {});
  }
  return g_.seq({g_.byte('['), Grammar::ref(ws()), Grammar::ref(body), Grammar::ref(ws()), g_.byte(']')});
}

const ojson* tool_function(const ojson& tool) {
  if (!tool.is_object()) return nullptr;
  const ojson& fn = tool.contains("function") ? tool.at("function") : tool;
  if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) return nullptr;
  return &fn;
}

const ojson& tool_parameters(const ojson& fn) {
  static const ojson kEmpty = ojson::object();
  return fn.contains("parameters") ? fn.at("parameters") : kEmpty;
}

// How a call writes a parameter: the texts around its name, and the one that closes its value.
struct ParamSyntax {
  std::string open, named, close;
  bool escaped = false;   // the name's & < > " ' as entities
};
const ParamSyntax kQwenParam = {"<parameter=", ">\n", "\n</parameter>"};
const ParamSyntax kMuseParam = {"<atem:parameter name=\"", "\">", "</atem:parameter>", true};

std::string attribute(const std::string& name) {
  std::string out;
  for (const char ch : name) {
    switch (ch) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      default: out += ch;
    }
  }
  return out;
}

// One strict tool's parameters, each written as `syntax` has it and a newline, in the schema's order. With `tool` (its
// name) the log names each parameter with a length limit that is not enforced.
uint32_t call_params(Compiler& c, Grammar& g, const ojson& params, const std::string& at, const ParamSyntax& syntax,
                     const std::string& tool = "") {
  if (!params.is_object()) c.refuse(at, "a tool's parameters must be an object schema");
  std::set<std::string> required;
  if (const auto it = params.find("required"); it != params.end() && it->is_array())
    for (const ojson& k : *it)
      if (k.is_string()) required.insert(k.get<std::string>());
  std::vector<Elem> seq;
  const json root = params;   // where a parameter's "$ref" points
  if (const auto it = params.find("properties"); it != params.end() && it->is_object()) {
    for (const auto& [key, sub] : it->items()) {
      const std::string where = at + "/properties/" + key;
      std::vector<Elem> p = g.lit(syntax.open + (syntax.escaped ? attribute(key) : key) + syntax.named);
      // A parameter the call parser reads as text (server::convert_value: its schema allows a string and at most
      // null, by "type", "enum", "const", "anyOf", "$ref" ...) is written as raw text; any other as a JSON literal,
      // which the parser reads as JSON.
      if (const auto form = text_form(json(sub), root)) {
        // raw text up to the close: the values the schema lists as their raw texts (a null as `null`), else any text
        // of the string's minLength to maxLength characters, or `null` where the schema allows null
        const std::string& stop = syntax.close;
        std::vector<std::string> raw;
        if (form->listed)
          for (const std::string& text : *form->listed) raw.push_back(text + stop);
        for (const auto& [k, v] : sub.items())
          if (kUnsupported.contains(k)) c.unsupported(where, k);
        uint32_t text;
        if (!raw.empty()) {
          text = c.literal_alts(raw);
        } else {
          // A limit of more than kRawBound characters, and one the grammar has no room left for, is not enforced.
          uint32_t min = form->min_chars > kRawBound ? 0 : form->min_chars;
          const uint32_t max = form->max_chars > kRawBound ? kInf : form->max_chars;
          if (min > max) c.refuse(where, "\"minLength\" is more than \"maxLength\"");
          const bool limited = min != 0 || max != kInf;
          text = limited ? c.until_bounded(stop, min, max) : Grammar::kNoRule;
          if (!tool.empty() && (min != form->min_chars || max != form->max_chars || (limited && text == Grammar::kNoRule)))
            std::print(stderr, "structured output: a length limit of tool {}'s parameter {} is not enforced (limits of up "
                               "to {} characters are, while the request's grammar is below {} rules)\n",
                       tool, key, kRawBound, kRawRules);
          if (text == Grammar::kNoRule) {
            text = c.until(stop);
          } else if (form->null) {
            const uint32_t either = g.add_rule();
            g.alt(either, {Grammar::ref(text)});
            g.alt(either, g.lit("null" + stop));
            text = either;
          }
        }
        p.push_back(Grammar::ref(text));
        p.push_back(g.byte('\n'));
      } else {
        p.push_back(Grammar::ref(c.value(sub, where)));
        const std::vector<Elem> close = g.lit(syntax.close + "\n");
        p.insert(p.end(), close.begin(), close.end());
      }
      const uint32_t r = g.add_rule();
      g.alt(r, p);
      if (!required.contains(key)) g.alt(r, {});
      seq.push_back(Grammar::ref(r));
    }
  }
  return g.seq(seq);
}

// `g` laid out; a grammar nothing can follow to its end, and one that may begin in more ways than the matcher keeps, is
// the schema's fault (SchemaError naming `where`).
void finish(const std::shared_ptr<Grammar>& g, const std::string& where, size_t most = kMaxChoices) {
  try {
    g->finish();
  } catch (const grammar::GrammarError& e) {
    throw SchemaError(where + " allows no value that can be written: " + e.what() +
                      " (a schema that refers to itself needs a way out that does not)");
  }
  const grammar::Matcher m(g);
  if (m.start() == grammar::Matcher::kDead || m.stacks(m.start()) > most)
    throw SchemaError(where + " may begin in more than " + std::to_string(most) + " ways");
}

}  // namespace

void check_schema(const ojson& schema, bool strict, const std::string& where) {
  const auto g = std::make_shared<Grammar>();
  Compiler c(*g, schema, strict, where);
  g->set_root(c.value(schema, ""));
  finish(g, where);
}

void read_response_format(const ojson& rf, StructuredOutput& out) {
  if (rf.is_null()) return;
  if (!rf.is_object() || !rf.contains("type") || !rf.at("type").is_string())
    throw SchemaError("response_format must be an object with a type");
  const std::string type = rf.at("type").get<std::string>();
  if (type == "text") return;
  if (type == "json_object") {
    out.json = true;
    out.schema = nullptr;
    return;
  }
  if (type != "json_schema") throw SchemaError("response_format.type must be text, json_object or json_schema");
  const auto js = rf.find("json_schema");
  if (js == rf.end() || !js->is_object()) throw SchemaError("response_format.json_schema must be an object");
  out.json = true;
  out.strict = js->contains("strict") && js->at("strict").is_boolean() && js->at("strict").get<bool>();
  out.schema = js->contains("schema") ? js->at("schema") : ojson(nullptr);
  if (!out.schema.is_null()) check_schema(out.schema, out.strict, "response_format.json_schema.schema");
}

void read_output_format(const ojson& f, StructuredOutput& out) {
  if (f.is_null()) return;
  if (!f.is_object() || f.value("type", "") != "json_schema" || !f.contains("schema"))
    throw SchemaError("output_config.format must be {\"type\": \"json_schema\", \"schema\": ...}");
  out.json = true;
  out.strict = true;
  out.schema = f.at("schema");
  check_schema(out.schema, true, "output_config.format.schema");
}

void read_strict_tools(const ojson& tools, StructuredOutput& out) {
  if (!tools.is_array()) return;
  for (size_t i = 0; i < tools.size(); ++i) {
    const ojson* fn = tool_function(tools[i]);
    if (!fn || !fn->contains("strict") || !fn->at("strict").is_boolean() || !fn->at("strict").get<bool>()) continue;
    const std::string where = "tool " + fn->at("name").get<std::string>() + "'s parameters";
    const ojson& params = tool_parameters(*fn);
    // the arguments as both call syntaxes write them: a JSON object, and Qwen XML's parameters
    check_schema(params, true, where);
    const auto g = std::make_shared<Grammar>();
    Compiler c(*g, params, true, where);
    g->set_root(call_params(c, *g, params, "", kQwenParam));
    finish(g, where);
    out.strict_tools.push_back(fn->at("name").get<std::string>());
  }
}

namespace {
// A call written as JSON: {"name": NAME, `args_key`: ARGS}, the arguments held to the tool's schema where it is strict.
std::vector<Elem> json_call(Compiler& c, Grammar& g, const ojson& fn, const std::string& args_key, bool strict) {
  const std::string name = fn.at("name").get<std::string>();
  const Elem ws = Grammar::ref(c.ws());
  std::vector<Elem> e = {g.byte('{'), ws};
  const auto put = [&](const std::string& text) {
    const std::vector<Elem> l = g.lit(text);
    e.insert(e.end(), l.begin(), l.end());
    e.push_back(ws);
  };
  put("\"name\"");
  put(":");
  put(ojson(name).dump());
  put(",");
  put("\"" + args_key + "\"");
  put(":");
  Compiler tc(g, tool_parameters(fn), true, "tools." + name + ".parameters");
  e.push_back(Grammar::ref(strict ? tc.value(tool_parameters(fn), "") : c.any_value()));
  e.push_back(ws);
  e.push_back(g.byte('}'));
  return e;
}

// A reply of messages (CallSyntax::MuseMessages, InklingBlocks), from where the prompt ended. `first` is a message
// before any call, `later` one after a call; both begin behind the marker (Muse: and the role) that opens a message.
uint32_t message_reply(Compiler& c, Grammar& g, const OutputSpec& spec) {
  const OutputMarkers& mk = spec.markers;
  const bool muse = spec.calls == CallSyntax::MuseMessages, json = spec.out.json;
  const bool must = spec.calls_allowed && spec.call_required;
  std::vector<uint32_t> stop = mk.eos;
  for (const auto& m : {mk.start, mk.end, mk.message, mk.invoke})
    if (m) stop.push_back(*m);
  const Elem eos = g.marker(mk.eos), end = g.marker({*mk.end}), free = g.free(stop);
  const uint32_t first = g.add_rule(), later = g.add_rule();
  // the next message after one that ended (Muse: the end marker is this rule's, an <|eot|> may stand in its place)
  const auto next = [&](uint32_t message) {
    std::vector<Elem> e;
    if (muse) e.push_back(end);
    e.push_back(g.marker({*mk.start}));
    if (muse)
      for (const Elem x : g.lit("assistant")) e.push_back(x);
    e.push_back(Grammar::ref(message));
    return g.seq(e);
  };
  const uint32_t to_first = next(first), to_later = next(later);
  // what follows a message that is neither the JSON answer nor a call: the reply may end there unless it owes one
  const uint32_t open_end = g.add_rule(), after_call = g.add_rule();
  g.alt(open_end, {Grammar::ref(to_first)});
  if (!json && !must) g.alt(open_end, {eos});
  g.alt(after_call, {Grammar::ref(to_later)});
  g.alt(after_call, {eos});
  if (muse) g.alt(after_call, {end, eos});

  enum class Kind { Reasoning, Commentary, Answer };
  const auto opened = [&](Kind kind) {
    if (!muse) return std::vector<Elem>{g.marker({kind == Kind::Reasoning ? *mk.thinking : *mk.text})};
    std::vector<Elem> e = g.lit(kind == Kind::Reasoning ? " to=self" : kind == Kind::Answer ? " to=user" : " to=commentary");
    e.push_back(g.marker({*mk.message}));
    return e;
  };
  const auto message = [&](std::vector<Elem> head, uint32_t after) {
    head.push_back(free);
    if (!muse) head.push_back(end);
    head.push_back(Grammar::ref(after));
    return head;
  };
  for (const auto& [rule, after] : {std::pair{first, open_end}, std::pair{later, after_call}}) {
    g.alt(rule, message(opened(Kind::Reasoning), after));
    if (json) continue;
    if (muse) g.alt(rule, message(opened(Kind::Commentary), after));
    if (rule == later || !must) g.alt(rule, message(opened(Kind::Answer), after));
  }
  const uint32_t root = g.add_rule();
  if (json) {
    const Elem lead = Grammar::ref(c.ws_bounded(8));
    std::vector<Elem> e = {lead, Grammar::ref(spec.out.schema.is_null() ? c.any_object() : c.value(spec.out.schema, "")),
                           lead};
    if (!muse) e.push_back(end);
    e.push_back(eos);
    const uint32_t answer = g.seq(e);
    std::vector<Elem> head = opened(Kind::Answer);
    head.push_back(Grammar::ref(answer));
    g.alt(first, head);
    if (spec.in_answer) g.alt(root, {Grammar::ref(answer)});
  } else if (spec.in_answer) {
    g.alt(root, message({}, open_end));
  }

  if (spec.calls_allowed && spec.tools.is_array()) {
    const uint32_t call = g.add_rule();   // a call behind what opens its message, up to the message's end
    std::vector<std::string> begun;       // the texts a message may begin with
    if (muse) begun = {" to=self", " to=commentary"};
    const auto name_of = [](const ojson& fn) { return fn.at("name").get<std::string>(); };
    const auto add = [&](const std::string& to, const ojson* strict) {
      begun.push_back((muse ? " to=" : "") + to);
      std::vector<Elem> e = g.lit(begun.back());
      e.push_back(g.marker({muse ? *mk.message : *mk.invoke}));
      if (!strict) {
        e.push_back(free);
      } else if (muse) {
        const auto put = [&](const std::string& text) {
          for (const Elem x : g.lit(text)) e.push_back(x);
        };
        Compiler tc(g, tool_parameters(*strict), true, "tools." + to + ".parameters");
        put("<atem:function_calls>\n<atem:invoke name=\"" + attribute(to) + "\">\n");
        e.push_back(Grammar::ref(call_params(tc, g, tool_parameters(*strict), "", kMuseParam, to)));
        put("</atem:invoke>\n</atem:function_calls>");
        e.push_back(Grammar::ref(c.ws_bounded(4)));
      } else {
        const Elem ws = Grammar::ref(c.ws_bounded(4));
        e.push_back(ws);
        for (const Elem x : json_call(c, g, *strict, "args", true)) e.push_back(x);
        e.push_back(ws);
      }
      if (!muse) e.push_back(end);
      g.alt(call, e);
    };
    for (const ojson& t : spec.tools) {
      const ojson* fn = tool_function(t);
      if (!fn) continue;
      if (muse && t.contains("type") && t.at("type") == "namespace") {   // its members are the recipients
        if (t.contains("tools") && t.at("tools").is_array())
          for (const ojson& inner : t.at("tools"))
            if (const ojson* member = tool_function(inner)) add(name_of(*fn) + "." + name_of(*member), nullptr);
        continue;
      }
      const bool strict = std::ranges::find(spec.out.strict_tools, name_of(*fn)) != spec.out.strict_tools.end();
      add(name_of(*fn), strict ? fn : nullptr);
    }
    g.alt(first, {Grammar::ref(call), Grammar::ref(after_call)});
    g.alt(later, {Grammar::ref(call), Grammar::ref(after_call)});
    if (must) {   // the server closes a message the model has begun as an empty one before it writes the call
      const uint32_t empty = g.add_rule();
      g.alt(empty, muse ? std::vector<Elem>{Grammar::ref(to_first)} : std::vector<Elem>{end, Grammar::ref(to_first)});
      if (muse) g.alt(empty, {g.marker({*mk.message}), Grammar::ref(to_first)});
      for (const std::string& text : begun) {
        uint32_t rest = empty;
        for (size_t i = text.size(); i-- > 0;) {
          const uint32_t from = g.add_rule();
          g.alt(from, {g.byte(static_cast<unsigned char>(text[i])), Grammar::ref(rest)});
          if (i != 0) g.alt(from, {Grammar::ref(empty)});
          rest = from;
        }
        g.alt(first, {Grammar::ref(rest)});
      }
    }
    if (spec.in_answer) {   // the answer's message closed empty, or (Inkling) the call written into it
      if (muse) g.alt(root, {Grammar::ref(to_first)});
      else g.alt(root, {end, Grammar::ref(to_first)});
      if (!muse) g.alt(root, {Grammar::ref(call), Grammar::ref(after_call)});
    }
  }
  if (!spec.in_answer) g.alt(root, {Grammar::ref(muse ? first : to_first)});
  return root;
}
}  // namespace

std::string output_grammar_key(const OutputSpec& s) {
  ojson k = {{"json", s.out.json},
             {"schema", s.out.schema},
             {"strict", s.out.strict},
             {"strict_tools", s.out.strict_tools},
             {"calls", static_cast<int>(s.calls)},
             {"calls_allowed", s.calls_allowed},
             {"call_required", s.call_required},
             {"starts_thinking", s.starts_thinking},
             {"opens_thinking", s.opens_thinking},
             {"in_answer", s.in_answer},
             {"eos", s.markers.eos}};
  for (const auto& [name, m] : {std::pair{"think_open", s.markers.think_open}, {"think_close", s.markers.think_close},
                                {"call_open", s.markers.call_open}, {"call_close", s.markers.call_close},
                                {"start", s.markers.start}, {"end", s.markers.end}, {"message", s.markers.message},
                                {"thinking", s.markers.thinking}, {"text", s.markers.text}, {"invoke", s.markers.invoke}})
    k[name] = m ? ojson(*m) : ojson(nullptr);
  // the strict tools' names and schemas (the rest of the tools only by name)
  ojson tools = ojson::array();
  if (s.tools.is_array())
    for (const ojson& t : s.tools)
      if (const ojson* fn = tool_function(t)) {
        const std::string name = fn->at("name").get<std::string>();
        const bool strict = std::ranges::find(s.out.strict_tools, name) != s.out.strict_tools.end();
        tools.push_back({name, strict ? tool_parameters(*fn) : ojson(nullptr)});
      }
  k["tools"] = tools;
  return k.dump();
}

std::shared_ptr<const grammar::Grammar> output_grammar(const OutputSpec& spec) {
  auto g = std::make_shared<Grammar>();
  const ojson kNull;
  const ojson& root_schema = spec.out.json && !spec.out.schema.is_null() ? spec.out.schema : kNull;
  Compiler c(*g, root_schema, spec.out.strict, "response_format.json_schema.schema");
  const OutputMarkers& mk = spec.markers;
  if (spec.calls == CallSyntax::MuseMessages || spec.calls == CallSyntax::InklingBlocks) {
    g->set_root(message_reply(c, *g, spec));
    finish(g, "the request's schemas", grammar::Matcher::kMaxStacks);
    return g;
  }
  const uint32_t lead = c.ws_bounded(8);

  // one call after its open marker
  uint32_t call = Grammar::kNoRule;
  const bool calls = spec.calls_allowed && mk.call_open && mk.call_close;
  if (calls) {
    const Elem close = g->marker({*mk.call_close});
    std::vector<const ojson*> fns;
    if (spec.tools.is_array())
      for (const ojson& t : spec.tools)
        if (const ojson* fn = tool_function(t)) fns.push_back(fn);
    const auto strict = [&](const ojson& fn) {
      return std::ranges::find(spec.out.strict_tools, fn.at("name").get<std::string>()) != spec.out.strict_tools.end();
    };
    const bool any_strict = std::ranges::any_of(fns, [&](const ojson* fn) { return strict(*fn); });
    call = g->add_rule();
    if (!any_strict || spec.calls == CallSyntax::None) {
      g->alt(call, {g->free({*mk.call_close}), close});
    } else if (spec.calls == CallSyntax::QwenXml) {
      const uint32_t names = g->add_rule();
      const uint32_t tail_ws = c.ws_bounded(4);
      for (const ojson* fn : fns) {
        const std::string name = fn->at("name").get<std::string>();
        Compiler tc(*g, tool_parameters(*fn), true, "tools." + name + ".parameters");
        std::vector<Elem> e = g->lit(name + ">");
        if (strict(*fn)) {
          e.push_back(g->byte('\n'));
          e.push_back(Grammar::ref(call_params(tc, *g, tool_parameters(*fn), "", kQwenParam, name)));
          const std::vector<Elem> end = g->lit("</function>");
          e.insert(e.end(), end.begin(), end.end());
          e.push_back(Grammar::ref(tail_ws));
        } else {
          e.push_back(g->free({*mk.call_close}));
        }
        e.push_back(close);
        g->alt(names, e);
      }
      std::vector<Elem> e = g->lit("\n<function=");
      e.push_back(Grammar::ref(names));
      g->alt(call, e);
    } else {   // hermes JSON: {"name": NAME, "arguments": ARGS}
      std::vector<Elem> e = {Grammar::ref(lead)};
      const uint32_t body = g->add_rule();
      for (const ojson* fn : fns) g->alt(body, json_call(c, *g, *fn, "arguments", strict(*fn)));
      e.push_back(Grammar::ref(body));
      e.push_back(Grammar::ref(c.ws_bounded(4)));
      e.push_back(close);
      g->alt(call, e);
    }
  }

  const Elem eos = g->marker(mk.eos);
  uint32_t answer = g->add_rule();
  if (spec.out.json) {
    const uint32_t value = spec.out.schema.is_null() ? c.any_object() : c.value(spec.out.schema, "");
    g->alt(answer, {Grammar::ref(lead), Grammar::ref(value), Grammar::ref(lead), eos});
    if (calls) {   // calls in place of the JSON: each followed by another or the EOS
      const uint32_t after = g->add_rule();
      g->alt(after, {Grammar::ref(lead), g->marker({*mk.call_open}), Grammar::ref(call), Grammar::ref(after)});
      g->alt(after, {Grammar::ref(lead), eos});
      g->alt(answer, {Grammar::ref(lead), g->marker({*mk.call_open}), Grammar::ref(call), Grammar::ref(after)});
    }
  } else if (calls) {   // free text, its calls held to their tools
    std::vector<uint32_t> stop = mk.eos;
    stop.push_back(*mk.call_open);
    g->alt(answer, {g->free(stop), g->marker({*mk.call_open}), Grammar::ref(call), Grammar::ref(answer)});
    g->alt(answer, {g->free(stop), eos});
  } else {
    g->alt(answer, {g->free({})});
  }

  if (calls && spec.call_required && !spec.out.json) {
    // the text before the required call neither ends the reply nor opens a reasoning
    std::vector<uint32_t> stop = mk.eos;
    stop.push_back(*mk.call_open);
    if (mk.think_open) stop.push_back(*mk.think_open);
    answer = g->seq({g->free(stop), g->marker({*mk.call_open}), Grammar::ref(call), Grammar::ref(answer)});
  }

  std::vector<Elem> root;
  // with a JSON answer or a required call the reasoning may not end the reply
  std::vector<uint32_t> stop = spec.out.json || spec.call_required ? mk.eos : std::vector<uint32_t>{};
  if (mk.think_close) stop.push_back(*mk.think_close);
  if (spec.starts_thinking && mk.think_close) {
    root = {g->free(stop), g->marker({*mk.think_close})};
  } else if (spec.opens_thinking && mk.think_open && mk.think_close) {
    const uint32_t think = g->add_rule();
    g->alt(think, {});
    g->alt(think, {Grammar::ref(lead), g->marker({*mk.think_open}), g->free(stop),
                   g->marker({*mk.think_close})});
    root = {Grammar::ref(think)};
  }
  root.push_back(Grammar::ref(answer));
  g->set_root(g->seq(root));
  finish(g, "the request's schemas", grammar::Matcher::kMaxStacks);
  return g;
}

}  // namespace server
