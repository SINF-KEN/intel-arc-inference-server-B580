# Tokenizer and chat template

This page describes how a chat request becomes token ids and how generated ids become text: the tokenizer, the chat
templates, tool calls and streaming. It is for integrators who compare prompts with another implementation, and for
developers who add a model.

```
request ─► chat template ─► tokenizer ─► prompt ids ─► prompt pass ─► decode
                                                                       │
                       response ◄── output parser ◄── detokeniser ◄── id
```

All of it runs on the host. Encoding runs once per request. Detokenising runs once per token while the card computes the
next one, so it does not slow decoding.

## Files the engine reads

| File in the checkpoint | Used for |
|---|---|
| `tokenizer.json` | the vocabulary, merges, pre-tokenizer pattern and added tokens |
| `chat_template.jinja` | the chat template |
| `generation_config.json` | the stop ids and the sampling defaults |
| `config.json` | `model_type`, which selects the chat format, and `vocab_size` |

The pre-tokenizer pattern (the rule that cuts text into words before the merges apply) is the one in `tokenizer.json`. A
different `pretokenize_regex` in `tokenizer_config.json` is not used. Ids at or above the tokenizer's vocabulary, which pad
the output head, are never generated.

## Tokenizer

The engine uses Hugging Face's `tokenizers` library (0.22.2), linked statically behind a small C interface in
`src/tokenizer/`. Its ids are those of the Python package: `tests/tokenizer/` compares encoding, decoding and streaming on
10,240 lines of text, code, CJK, emoji, whitespace runs and special tokens.

`POST /tokenize` and `POST /detokenize` give the server's ids for a text and the reverse.

The CMake option `B70_TOKENIZER` controls the component: `AUTO` (the default) builds it when a Rust toolchain is present,
`ON` requires it, `OFF` leaves it out.

## Chat templates

| Model | Template | Request options |
|---|---|---|
| Qwen3.8-27B, Qwen3.8-Flash-Next | the checkpoint's Jinja template | `enable_thinking` |
| Qwen4-35B-A3B | the release's own encoder, in code | `reasoning_effort` (`xhigh`, `high`, `low`, `off`), `enable_thinking`, `preserve_thinking` |
| Inkling 2 Mini | the checkpoint's Jinja template | `reasoning_effort` (a name, or a number from 0 to 0.99), `enable_thinking` |

Options are sent in `chat_template_kwargs`; `reasoning_effort` is also read from the top level of the request. A value a
model does not take is refused with a 400.

- **Jinja templates** are rendered by [minja](https://github.com/google/minja), with patches that make it render as Jinja2
  does (listed in `third_party/VERSIONS`). The template is rendered once at load, and one that cannot be evaluated stops
  the server at startup with the file's name and the error. Renders are compared byte for byte with `transformers`.
- **Qwen4-35B-A3B** follows the encoder its release ships. The prompt is built in pieces: the format's own markers are
  encoded as special tokens, and message data (content, reasoning, tool schemas) as plain text, so a `<think>` or
  `<|im_end|>` written by a user stays text. Rendering the release's Jinja file as one string can give different ids.
- **Roles.** The OpenAI role `developer` is passed as `system` to the templates that know `system` only. Muse Glimmer
  1.5's template has a `developer` role of its own and gets the message as sent: the first one is the system turn's
  instructions, a later one a developer message. A role a template does not know is refused with a 400.
- **Numbers.** A tool call's arguments keep their integers digit by digit, whatever their length, from the request into
  the prompt and from the model's call into the reply, for every model. A number too large for a double (an integer
  of more than 308 digits) is not JSON to the server: a request holding one is refused with a 400, and a call the
  model writes with one comes back with that value as text, or as content where the whole call is JSON. A float is
  written as Python writes it (`1.1`, `1000000000000000.0`, `1e+16`), which is what the templates' `tojson` prints.
- **Content.** An assistant message may leave `content` out, as clients do beside `tool_calls`; it reads as `null`. Every
  other role needs it.
- **Key order.** `messages`, `tools` and tool-call arguments reach the template in the order the client wrote them, and a
  parsed tool call keeps the model's argument order, so a call sent back renders to the ids the model wrote and the
  prefix cache covers it.

## Tool calls

Tool definitions are written into the prompt by the template. The server parses the calls out of the output and returns
them in OpenAI's or Anthropic's form:

| Model | Format in the output |
|---|---|
| Qwen models | XML: `<tool_call>`, `<function=NAME>`, `<parameter=NAME>` |
| Inkling 2 Mini | a block with the tool's name and a JSON object |
| Muse Glimmer 1.5 | a message to the tool: `<atem:function_calls>`, `<atem:invoke name="NAME">`, `<atem:parameter name="NAME">` |

`tool_choice` `required` or a named tool makes the server open the call itself, after the reasoning. Muse Glimmer 1.5
is the exception under `required` with several tools: its call is a message to the tool, which the model has to name,
so the server keeps the turn from ending or going to the user before such a message
([17-running-models.md](17-running-models.md#muse-glimmer-15)).

When the model ends its output while its reasoning is still open, and the reasoning ends in one or more complete calls to
tools of the request, those are returned as tool calls and the text before them as the reasoning. Every other call text in
the reasoning stays reasoning. A stream holds such text back until it is settled.

## Streaming

A character can span several tokens. The detokeniser holds an incomplete character back and sends it once complete, so a
stream contains only valid UTF-8 and its parts add up to the text of a one-shot decode. `stop` strings are matched on the
decoded text, stop ids on each id.

## Adding a tokenizer or template

A new model's tokenizer must reproduce the Python package's ids on the corpus in `tests/tokenizer/`, and its template the
bytes of `tokenizer.apply_chat_template(...)` for plain, multi-turn, thinking and tool conversations. The existing
`*_test.cc` files there show both.
