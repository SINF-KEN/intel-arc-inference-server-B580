// The C ABI of the Rust crate. Allocation rule: every out-pointer is
// Rust-allocated and released ONLY by b70_tok_free_buf. Every function returns
// 0 on success, <0 on error; b70_tok_last_error() describes the most recent
// error on this thread.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct b70_tok b70_tok;

int b70_tok_new(const char* tokenizer_json_path, b70_tok** out);
void b70_tok_free(b70_tok* t);

// Vocab INCLUDING added tokens (248,077 for the checkpoint - docs/11-tokenizer-and-chat-template.md).
uint32_t b70_tok_vocab_size(const b70_tok* t);

// text: UTF-8, `len` bytes (no NUL needed). add_special=0 is what the golden
// prompts and the chat path use (the template already wrote <|im_start|>...).
int b70_tok_encode(const b70_tok* t, const char* text, size_t len,
                   int add_special, int replace_invalid_utf8, uint32_t** out_ids, size_t* out_n);
// b70_tok_encode without special additions and with no added token matched: every byte of `text` is encoded by the
// model as plain text (a "<|im_end|>" inside it is its pieces, never the added token's id).
int b70_tok_encode_plain(const b70_tok* t, const char* text, size_t len, uint32_t** out_ids, size_t* out_n);
// b70_tok_encode without special additions, with each id's byte end in `text` where the id is a split point: an
// added token matched on the raw text with no strip or word rule (the tokenizer splits the text at it before any
// other rule, so the ids after it are the encode of the text after it); 0 for every other id.
int b70_tok_encode_ends(const b70_tok* t, const char* text, size_t len,
                        uint32_t** out_ids, uint32_t** out_ends, size_t* out_n);
// b70_tok_encode without special additions, with each id's character (Unicode scalar) offsets in `text`: out_offsets
// holds 2 x out_n values, each id's start and end (free it with is_ids=1 and 2 x out_n).
int b70_tok_encode_offsets(const b70_tok* t, const char* text, size_t len,
                           uint32_t** out_ids, uint32_t** out_offsets, size_t* out_n);
// The longest added token's bytes.
uint32_t b70_tok_longest_added(const b70_tok* t);
// Encode every text on one thread from here on (a long text is otherwise encoded in pieces on several, to the same ids).
void b70_tok_serial(b70_tok* t);
// 1 when a decode is the ids' bytes end to end (the byte-level decoder): after ids whose text ends on a whole
// character, the next ids decode alone to the text they add.
int b70_tok_byte_level(const b70_tok* t);
int b70_tok_decode(const b70_tok* t, const uint32_t* ids, size_t n,
                   int skip_special, char** out_utf8, size_t* out_len);

// The piece for one id (e.g. "Ġthe" in byte-level form - for debugging only).
int b70_tok_id_to_token(const b70_tok* t, uint32_t id, char** out,
                        size_t* out_len);
// -1 if unknown.
int64_t b70_tok_token_to_id(const b70_tok* t, const char* token, size_t len);

void b70_tok_free_buf(void* p, size_t len_or_n, int is_ids);
const char* b70_tok_last_error(void);

#ifdef __cplusplus
}
#endif
