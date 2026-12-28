#pragma once
// What an engine adapter answers of the server's engine interfaces (server::EngineIface, server::BatchEngineIface), read
// from the types by static reflection: nothing is constructed and no device is touched.
#include <algorithm>
#include <cstdint>
#include <meta>
#include <string>
#include <string_view>
#include <vector>

namespace engine_calls {

// the interface's virtual calls, in its order
consteval std::vector<std::meta::info> of(std::meta::info iface) {
  std::vector<std::meta::info> out;
  for (std::meta::info f : std::meta::members_of(iface, std::meta::access_context::unchecked()))
    if (std::meta::is_function(f) && std::meta::is_virtual(f) && std::meta::has_identifier(f)) out.push_back(f);
  return out;
}

consteval bool declares(std::meta::info type, std::meta::info iface, std::string_view call) {
  if (type == iface) return false;
  for (std::meta::info f : std::meta::members_of(type, std::meta::access_context::unchecked()))
    if (std::meta::is_function(f) && std::meta::is_virtual(f) && std::meta::has_identifier(f) &&
        std::meta::identifier_of(f) == call)
      return true;
  for (std::meta::info b : std::meta::bases_of(type, std::meta::access_context::unchecked()))
    if (declares(std::meta::dealias(std::meta::type_of(b)), iface, call)) return true;
  return false;
}
// Whether T, or a base of T below the interface, answers `call` itself.
template <class T, class Iface>
consteval bool overrides(std::string_view call) {
  return declares(std::meta::dealias(^^T), ^^Iface, call);
}
template <class Iface>
consteval bool has(std::string_view call) {
  return std::ranges::any_of(of(^^Iface), [&](std::meta::info f) { return std::meta::identifier_of(f) == call; });
}

// A call an adapter leaves to the interface's default, and why that default is right there.
struct Left {
  std::string_view call, why;
};
// What is wrong with T's calls and their reasons, empty when nothing is: a call neither answered nor named, a reason
// for a call it answers, one for a call the interface has not, one without words.
template <class T, class Iface>
consteval std::string_view problem(const std::vector<Left>& left) {
  std::string out;
  for (std::meta::info f : of(^^Iface)) {
    const std::string_view call = std::meta::identifier_of(f);
    const bool named = std::ranges::any_of(left, [&](const Left& l) { return l.call == call; });
    if (overrides<T, Iface>(call) == named)
      out += std::string(call) + (named ? ": answered, yet named with a reason; " : ": neither answered nor named with a reason; ");
  }
  for (const Left& l : left) {
    if (!has<Iface>(l.call)) out += std::string(l.call) + ": no such call; ";
    if (l.why.empty()) out += std::string(l.call) + ": no reason; ";
  }
  return std::define_static_string(out);
}

}  // namespace engine_calls
