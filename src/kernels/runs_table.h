// runs_table.h - the segment table and the per-request arguments of a list over several requests' runs in one launch
// (RUNS 4, 8 or 16: attn.cl / kv8.cl's attn_prep, q4_qsa.cl, q4_qsa_attn.cl, gdn_step.cl). Byte z of `run_r0` is
// request z's first row in the list, byte z of `run_n` its rows: two u32 words at 4 runs, two u64 at 8 (a tp card's
// 32-row list of eight requests), two ulong2 at 16 (its 64-row list of sixteen: 16 bytes each, .s0 runs 0..7, .s1 runs
// 8..15). Request 0's pointers are the kernel's plain arguments, requests 1..RUNS - 1 theirs after them, one list a
// name (RUNS_PTRS). Integer bookkeeping only: a row's arithmetic is its request's own launch's.
#if RUNS != 4 && RUNS != 8 && RUNS != 16
#error "runs_table.h: RUNS 4, 8 or 16"
#endif
#if RUNS == 16
typedef ulong2 run_word;
#define RUN_BYTE(w, z) ((uint)(((z) < 8 ? (w).s0 : (w).s1) >> (8 * ((z) & 7u))) & 0xFFu)
#else
#if RUNS == 8
typedef ulong run_word;
#else
typedef uint run_word;
#endif
#define RUN_BYTE(w, z) ((uint)((w) >> (8 * (z))) & 0xFFu)
#endif
// row m's request: the last run whose first row is at or below it (run 0's first row is 0)
inline uint run_of(uint m, run_word run_r0) {
  uint z = 0;
  for (uint i = 1; i < RUNS; ++i) {
    const uint r0 = RUN_BYTE(run_r0, i);
    if (r0 != 0 && m >= r0) z = i;
  }
  return z;
}
// `, T name1, T name2, ...`: requests 1..RUNS - 1's arguments of one name
#if RUNS == 16
#define RUNS_PTRS(T, name)                                                                                     \
  , T name##1, T name##2, T name##3, T name##4, T name##5, T name##6, T name##7, T name##8, T name##9, T name##10, \
      T name##11, T name##12, T name##13, T name##14, T name##15
#define RUN_PICK(var, name, z)       \
  if ((z) == 1) var = name##1;       \
  if ((z) == 2) var = name##2;       \
  if ((z) == 3) var = name##3;       \
  if ((z) == 4) var = name##4;       \
  if ((z) == 5) var = name##5;       \
  if ((z) == 6) var = name##6;       \
  if ((z) == 7) var = name##7;       \
  if ((z) == 8) var = name##8;       \
  if ((z) == 9) var = name##9;       \
  if ((z) == 10) var = name##10;     \
  if ((z) == 11) var = name##11;     \
  if ((z) == 12) var = name##12;     \
  if ((z) == 13) var = name##13;     \
  if ((z) == 14) var = name##14;     \
  if ((z) == 15) var = name##15
#elif RUNS == 8
#define RUNS_PTRS(T, name) , T name##1, T name##2, T name##3, T name##4, T name##5, T name##6, T name##7
#define RUN_PICK(var, name, z)       \
  if ((z) == 1) var = name##1;       \
  if ((z) == 2) var = name##2;       \
  if ((z) == 3) var = name##3;       \
  if ((z) == 4) var = name##4;       \
  if ((z) == 5) var = name##5;       \
  if ((z) == 6) var = name##6;       \
  if ((z) == 7) var = name##7
#else
#define RUNS_PTRS(T, name) , T name##1, T name##2, T name##3
#define RUN_PICK(var, name, z)       \
  if ((z) == 1) var = name##1;       \
  if ((z) == 2) var = name##2;       \
  if ((z) == 3) var = name##3
#endif
#define RUNS_TABLE_ARGS , const run_word run_r0, const run_word run_n
