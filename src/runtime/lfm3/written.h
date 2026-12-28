#pragma once
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

// Text the way d1's host code reads it - Unicode scalars (wchar_t is 32 bits on Linux and macOS), Python's
// whitespace and strip - and d1's strict readings of a value read from a state (its parsing.py): a number with its
// currency, percent sign, grouping and scale word, never converted; a date in ISO 8601, never with an invented
// century, day order or time. Their rules are d1's; the code is ours, over std::wregex, whose \d, \w, \b and case
// folding are ASCII where Python's are Unicode (a value written in other scripts' digits reads as nothing here).
namespace runtime::lfm3 {

std::wstring widen(std::string_view utf8);   // invalid bytes read as U+FFFD
std::string narrow(std::wstring_view text);
bool is_space(wchar_t c);                    // str.isspace
std::wstring strip(std::wstring_view s);     // str.strip()
std::wstring rstrip(std::wstring_view s);
// casefold, NFKD and the combining marks dropped (Latin, Greek, Cyrillic, the general punctuation and the fullwidth
// forms: the scripts d1's month and weekday names are written in)
std::wstring fold(std::wstring_view s);

// The written magnitude of `text` (a read's span) in its state `context`: an integer, a float, or null when the
// writing does not settle one value. `unit`: the question's own.
nlohmann::ordered_json parse_number(std::wstring_view text, std::wstring_view context,
                                    const std::optional<std::wstring>& unit);
// A percent sign or the one currency `text` writes, or none.
std::optional<std::wstring> written_unit(std::wstring_view text);
// The ISO 8601 date (with the written time and offset, if any) and whether the day order stayed ambiguous.
std::pair<std::optional<std::string>, bool> parse_date(std::wstring_view text, std::wstring_view context);

}  // namespace runtime::lfm3
