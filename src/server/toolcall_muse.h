#pragma once

// Muse Glimmer 1.5's reasoning, text and tool calls in the generated text.
//
// The prompt ends with "<|start|>assistant" (the template's generation prompt), so the output starts inside a message
// header. A reply is a list of messages, each "<|start|>assistant to=RECIPIENT<|message|>BODY" closed by <|eom|>
// (more follows) or <|eot|> (the turn's end, an EOS); the header after the prompt's "<|start|>assistant" is just
// " to=RECIPIENT". The template writes an assistant message back the same way:
//   to=self        reasoning_content
//   to=user        content (the turn's answer), to=commentary content before tool calls
//   to=NAME        a tool call, the body <atem:function_calls>\n<atem:invoke name="NAME">\n
//                  <atem:parameter name="KEY">VALUE</atem:parameter>\n...</atem:invoke>\n</atem:function_calls>
//                  - VALUE a string as written (white space kept), any other type as its JSON (server::convert_value
//                  types it by the tool's schema); a name's &amp; &lt; &gt; &quot; &#39; are read back
//
// The markers are ids, never text. The server hands each marker id to the parser as a two-byte code (muse_mark: 0xFF
// and a letter, a byte no text holds), and every other id as its text. So "<|eot|>", "<|start|>" or a whole rendered
// turn spelled out in a call's value - a template, a fixture, this file - is text of that value: it neither ends the
// message nor opens another one. A message marker inside a body is dropped.
//
// A call's message is read when it has closed, from its first byte to its last: <atem:function_calls>, one or more
// <atem:invoke> (each a call of its own, with its own id; the template asks for one a message), the block's close
// (it may be missing: every invoke closed itself), and nothing else. A parameter the tool's schema does not name is
// a parameter of the call like any other, and of one written twice the last value stays: the client refuses them.
// A value may quote call markup where the markup is balanced inside the value - every close tag of a parameter or
// an invoke after its own open tag, every open tag closed: a parameter, several, a whole call. So a value ends at
// the first </atem:parameter> that leaves it balanced and from which the rest of the message still reads to its
// end; a close tag that would leave it unbalanced is the value's end, and what follows is the call's next
// parameter. Only where no balanced reading reaches the message's end may a value hold unbalanced markup (a close
// tag alone), again ended by the first close tag from which the rest reads. An invoke's name that is no tool of the
// request while its part after the last dot is one ("functions.grep") is that tool.
// A message to a tool that does not read that way is content, as written, and so is one that opens with other text,
// from its first byte. A header without "to=" whose body opens a call block is a call; any other is content. A
// request without tools: a to=NAME message is content. A header that another marker ends before <|message|> is an
// empty message; one that holds a line break or more than kHeaderMax bytes is no header but content, to the
// message's end.
// A message the length cut: reasoning or content keeps its text, a call's message gives nothing - no call (a call is
// never executed with a value cut short, and a cut inside a quoted call cannot be told from the call's own end) and
// no content. Content of two messages is parted by an empty line. Text outside any message is content.
// Pure host code.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/toolcall.h"

namespace server {

// The codes the parser, the loop guard and the tool opener read for the format's marker ids.
namespace muse_mark {
inline constexpr char kLead = '\xFF';
inline constexpr std::string_view kStart = "\xFFS", kMessage = "\xFFM", kEom = "\xFF" "E", kEot = "\xFFT",
                                  kEnd = "\xFFX";
}  // namespace muse_mark

// `text` with the markers it spells out as their codes: the form of text the server writes itself (a close of the
// reasoning, a call's header), and of a whole output in a test.
std::string muse_marked(std::string_view text);

class MuseOutputStream : public OutputParser {
 public:
  explicit MuseOutputStream(nlohmann::json tools, bool in_content = false);
  std::vector<Delta> push(const std::string& piece) override;   // a marker's code is never split over pieces
  std::vector<Delta> finish(bool eos = true) override;

  static constexpr size_t kHeaderMax = 256;

 private:
  enum class State { Between, Header, Body };
  enum class Kind { Reasoning, Content, Call };
  void run(std::vector<Delta>& out, bool final, bool eos);
  Run read_run(const std::string& text, size_t at) const override;
  void emit(std::vector<Delta>& out, Delta::Kind kind, std::string text, bool message = true);
  void close_call(std::vector<Delta>& out, bool cut);
  void end_message();

  State state_ = State::Header;
  Kind kind_ = Kind::Content;
  nlohmann::json tools_;
  std::string buf_, header_, call_;
  bool drift_ = false;   // Between: text outside a message has begun
  bool said_ = false;    // an earlier message sent content
  bool fresh_ = true;    // this message has sent no content yet
  uint32_t calls_ = 0;
  uint64_t seed_;
};

// The whole of `text`, its markers spelled out (muse_marked reads them), through a stream.
ParsedOutput parse_output_muse(const std::string& text, const nlohmann::json& tools, bool in_content = false);

}  // namespace server
