#pragma once

// Tool-call arguments with every integer's digits kept. nlohmann::json holds an integer of up to 64 bits exactly and
// reads a longer one as a double, so 100000000000000000000 would come back as 1e+20. The chat templates print an
// argument the way Python prints an int, digit by digit, and a client must get back the number the model wrote, so
// parse_exact keeps a longer integer as its digits: a binary value holding the literal's text (JSON text has no binary
// values, so nothing else parses to one). The prompt renderers (server/chat_muse.cc, server/chat_qwen4.cc, minja's
// Value) print such a value as the integer, and dump_exact writes it into a reply as the number. A float goes into a
// prompt as Python's repr of it (python_float_repr), which is what a template's tojson and str() write. Pure host
// code; tested by tests/server/chat_history_test.cc.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace server {

// An integer of more than 64 bits, as parse_exact keeps it.
inline bool is_big_integer(const nlohmann::ordered_json& v) { return v.is_binary(); }
inline std::string big_integer_digits(const nlohmann::ordered_json& v) {
  const auto& bytes = v.get_binary();
  return std::string(bytes.begin(), bytes.end());
}

// Python's repr of a float: the shortest digits that read back as the same double, positional with ".0" for a whole
// number, scientific with a signed exponent of at least two digits when the decimal exponent is below -4 or above 15
// (1.0, 2.5, 1000000000000000.0, 1e+16, 1e-05).
inline std::string python_float_repr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  char buf[40];
  for (int digits = 1; digits <= 17; ++digits) {
    std::snprintf(buf, sizeof(buf), "%.*e", digits - 1, v);
    if (std::strtod(buf, nullptr) == v) break;
  }
  std::string s(buf);
  const bool neg = s[0] == '-';
  if (neg) s.erase(0, 1);
  const size_t e = s.find('e');
  const int exp10 = std::atoi(s.c_str() + e + 1);
  std::string ds;
  ds.reserve(e);
  for (size_t i = 0; i < e; ++i)
    if (s[i] != '.') ds.push_back(s[i]);
  while (ds.size() > 1 && ds.back() == '0') ds.pop_back();
  const int n = static_cast<int>(ds.size());
  std::string out;
  if (ds == "0") {
    out = "0.0";
  } else if (exp10 < -4 || exp10 >= 16) {
    out = ds.substr(0, 1);
    if (n > 1) out += "." + ds.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof(eb), "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
    out += eb;
  } else {
    const int decpt = exp10 + 1;
    if (decpt <= 0)
      out = "0." + std::string(static_cast<size_t>(-decpt), '0') + ds;
    else if (decpt >= n)
      out = ds + std::string(static_cast<size_t>(decpt - n), '0') + ".0";
    else
      out = ds.substr(0, static_cast<size_t>(decpt)) + "." + ds.substr(static_cast<size_t>(decpt));
  }
  return neg ? "-" + out : out;
}

namespace json_exact_detail {

// nlohmann's SAX events into an ordered_json, as its own parser builds one (a repeated key keeps its first place and
// its last value), except for the long integers.
struct Builder {
  using ojson = nlohmann::ordered_json;
  ojson root;
  std::vector<ojson*> open;   // the containers being filled, outermost first
  std::string name;           // the key of the value that comes next (in an object)

  ojson* add(ojson v) {
    if (open.empty()) return &(root = std::move(v));
    if (open.back()->is_array()) {
      open.back()->push_back(std::move(v));
      return &open.back()->back();
    }
    return &((*open.back())[name] = std::move(v));
  }
  bool null() { return add(nullptr), true; }
  bool boolean(bool v) { return add(v), true; }
  bool number_integer(ojson::number_integer_t v) { return add(v), true; }
  bool number_unsigned(ojson::number_unsigned_t v) { return add(v), true; }
  bool number_float(ojson::number_float_t v, const std::string& literal) {
    // an integer literal reaches here only when it did not fit 64 bits
    if (literal.find_first_not_of("-0123456789") == std::string::npos)
      return add(ojson::binary(std::vector<std::uint8_t>(literal.begin(), literal.end()))), true;
    return add(v), true;
  }
  bool string(std::string& v) { return add(std::move(v)), true; }
  bool binary(ojson::binary_t&) { return false; }
  bool start_object(std::size_t) { return open.push_back(add(ojson::object())), true; }
  bool key(std::string& v) { return name = std::move(v), true; }
  bool end_object() { return open.pop_back(), true; }
  bool start_array(std::size_t) { return open.push_back(add(ojson::array())), true; }
  bool end_array() { return open.pop_back(), true; }
  bool parse_error(std::size_t, const std::string&, const ojson::exception&) { return false; }
};

inline void dump(std::string& out, const nlohmann::ordered_json& v) {
  using nlohmann::ordered_json;
  if (v.is_object()) {
    out += '{';
    bool first = true;
    for (const auto& [key, value] : v.items()) {
      if (!first) out += ',';
      first = false;
      out += ordered_json(key).dump(-1, ' ', false, ordered_json::error_handler_t::replace);
      out += ':';
      dump(out, value);
    }
    out += '}';
  } else if (v.is_array()) {
    out += '[';
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (i) out += ',';
      dump(out, v[i]);
    }
    out += ']';
  } else if (is_big_integer(v)) {
    out += big_integer_digits(v);
  } else {
    out += v.dump(-1, ' ', false, ordered_json::error_handler_t::replace);
  }
}

}  // namespace json_exact_detail

// `text` as JSON, keys in their order; discarded (is_discarded()) when it is not JSON.
inline nlohmann::ordered_json parse_exact(const std::string& text) {
  json_exact_detail::Builder builder;
  if (!nlohmann::ordered_json::sax_parse(text, &builder)) return nlohmann::ordered_json(nlohmann::detail::value_t::discarded);
  return std::move(builder.root);
}

// The compact JSON text of `v` (nlohmann's dump(), an invalid UTF-8 byte replaced), a long integer as its digits.
inline std::string dump_exact(const nlohmann::ordered_json& v) {
  std::string out;
  json_exact_detail::dump(out, v);
  return out;
}

// `v` with every long integer as the double nlohmann::json reads it as: for the readers of plain JSON numbers (tool
// schemas, output formats).
inline nlohmann::ordered_json without_big_integers(nlohmann::ordered_json v) {
  if (is_big_integer(v)) return std::strtod(big_integer_digits(v).c_str(), nullptr);
  if (v.is_structured())
    for (auto& item : v) item = without_big_integers(std::move(item));
  return v;
}

}  // namespace server
