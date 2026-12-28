// tp_mail.h - the tensor-parallel mailbox: an fp32 value crosses to the peer as one 32-bit word that is its own flag,
// so the sender needs no fence, trailer or call number and the reader no separate flag line. The word is the value's
// bits inverted and 0 means empty (a zeroed buffer is an empty mailbox); the one value whose inverse is 0 (the NaN
// 0xFFFFFFFF) is sent as the canonical NaN. The reader waits (bounded) until its words are non-zero, takes them and
// writes 0 back, so the box is empty again for the next call. The next call into the same box must come after another
// crossing that waited for the peer's words sent after this one was read, and a list's kernels run in order: the MoE
// crossings of Qwen4-35B-A3B and Flash-Next have each layer's mixer crossing between them (one box); crossings with
// nothing between them alternate two boxes by the chunk's call number (tp.cl tp_mail).
// The includer includes tp_wire.h first (SYS_LOAD, tp_record).
// The sender's words are plain stores (a sub-group's go out as whole lines) and nothing waits for them; the reader's
// loads are system-scope: a plain or volatile load can hold a stale line. A system-scope atomic store a word or a
// system-scope release fence after the plain stores is slower.
inline void mail_put(__global uint* p, float v) {
  uint w = ~as_uint(v);
  if (w == 0u) w = ~0x7fc00000u;
  *p = w;
}

// Waits for words a and b of this card's box (at most spin_limit rounds of loads; none after an earlier failure on the
// card), empties them and returns the two values; on a timeout records status 1 in `state` (got: a's word, stamp: b's,
// chunk: `j`) and returns zeros - the list finishes on them and the host throws.
inline float2 mail_take2(__global uint* box, size_t a, size_t b, __global uint* state, uint spin_limit, uint j) {
  uint wa = 0u, wb = 0u;
  if (SYS_LOAD(state, memory_order_relaxed) == 0u) {
    uint i = 0u;
    do {
      if (wa == 0u) wa = SYS_LOAD(box + a, memory_order_relaxed);
      if (wb == 0u) wb = SYS_LOAD(box + b, memory_order_relaxed);
    } while ((wa == 0u || wb == 0u) && ++i < spin_limit);
    if (wa == 0u || wb == 0u) tp_record(state, 1u, wa, wb, 0u, j);
  }
  box[a] = 0u;
  box[b] = 0u;
  return (float2)(wa != 0u ? as_float(~wa) : 0.f, wb != 0u ? as_float(~wb) : 0.f);
}

// mail_take2's wait for one word.
inline float mail_take(__global uint* box, size_t a, __global uint* state, uint spin_limit, uint j) {
  uint w = 0u;
  if (SYS_LOAD(state, memory_order_relaxed) == 0u) {
    uint i = 0u;
    do {
      w = SYS_LOAD(box + a, memory_order_relaxed);
    } while (w == 0u && ++i < spin_limit);
    if (w == 0u) tp_record(state, 1u, 0u, 0u, 0u, j);
  }
  box[a] = 0u;
  return w != 0u ? as_float(~w) : 0.f;
}
