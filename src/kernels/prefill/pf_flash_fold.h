// pf_flash_fold.h - the span fold of the prompt flash attention (FOLD=1), shared by pf_flash_attn.cl and kv8.cl so
// every form folds with the same text. Unset (every command line without it), nothing here is used.
//
// A row's keys are cut at fixed absolute boundaries: span j is keys [j span, (j + 1) span) up to the row's causal
// end, `span` a multiple of the 64-key tile and the same number in every launch of an engine, never a function of the
// chunk's start or length. Each span's (m, l, o) is the online softmax of its tiles in ascending order from fresh
// accumulators - what the split form's work-group computes. The spans are then folded in ascending order into the
// row's state (M, L, O):
//   span 0   (M, L, O) = (m, l, o)
//   span j   Mn = fmax(M, m); wf = EXPF(M - Mn); ws = EXPF(m - Mn);
//            L = fma(L, wf, l * ws); O = fma(O, wf, o * ws); M = Mn
// and the row is O * (1 / L). A row folds exactly the spans that hold one of its keys (j span <= its position), so
// its output is a function of its position alone: the same bits in a 2048-row chunk's one-pass walk, which folds at
// every span boundary it crosses, and in a short chunk's split, whose spans pf_flash_merge folds.
//
// The one-pass walk keeps the open span in its registers and the state in memory: O in pf_o's rows (read,
// folded and written back once a span, 8 KB a sub-group against the span's ~1 MB of keys at span 1024), M and L in
// SLM, each sub-group its own slot. So the tile loop holds no register it did not hold before.
//
// A fold's M, L and weights are a row's numbers, the same in every lane, so the fold holds them one row a lane - lane
// l the row l & 7, one register in place of a float8's eight - and takes row r's from lane r by sub_group_broadcast, a
// scalar operand of that row's fold: the values and the operations of the float8 form, component for component. M and
// L are 16 floats a row block in SLM, a slot a lane: every lane stores its row's and reads back only its own slot, so
// no work-item reads SLM another one wrote and the walks need no barrier for it.
//
// The macros read the kernel's `pos`, `rows`, `l` (sub-group lane), HD and EXPF.
#ifndef FOLD
#define FOLD 0
#endif
#if FOLD
#define FOLD_M(M, m) fmax(M, m)
#define FOLD_W(x, Mn) EXPF((x) - (Mn))
#define FOLD_ADD(X, wf, x, ws) fma(X, wf, (x) * (ws))
#define FOLD_O_AT(Oh, da, rr) (__global void*)(Oh), HD * 4, (int)rows, HD * 4, (int2)((int)(16u * (da)), (int)(rr))
// Component r of v (every lane holds the same eight): this lane's row's number.
inline float fold_pick(float8 v, uint r) {
  const float lo = r == 0u ? v.s0 : r == 1u ? v.s1 : r == 2u ? v.s2 : v.s3;
  const float hi = r == 4u ? v.s4 : r == 5u ? v.s5 : r == 6u ? v.s6 : v.s7;
  return r < 4u ? lo : hi;
}
// This lane's row (fr = l & 7, row rr + fr) against the span starting at key js: its folded max fM, the span's fm,
// whether the row holds a key of the span (fsee), the new max fMn and the two weights - one row a lane.
#define FOLD_ROW(js, rr, m, Ms)                                                                               \
  const uint fr = l & 7u;                                                                                     \
  const float fm = fold_pick(m, fr), fM = (Ms)[l];                                                            \
  const bool fsee = (int)(pos + (rr) + fr) >= (int)(js);                                                      \
  const float fMn = FOLD_M(fM, fm), fwf = FOLD_W(fM, fMn), fws = FOLD_W(fm, fMn);
// The eight rows' weights and masks as float8 / int8 of scalars: component r from lane r.
#define FOLD_BR(r)                                                                                            \
  bwf.s##r = sub_group_broadcast(fwf, r);                                                                     \
  bws.s##r = sub_group_broadcast(fws, r);                                                                     \
  bsee.s##r = sub_group_broadcast(fsi, r);
#define FOLD_ROWS()                                                                                           \
  float8 bwf, bws;                                                                                            \
  int8 bsee;                                                                                                  \
  {                                                                                                           \
    const int fsi = fsee ? -1 : 0;                                                                            \
    FOLD_BR(0) FOLD_BR(1) FOLD_BR(2) FOLD_BR(3) FOLD_BR(4) FOLD_BR(5) FOLD_BR(6) FOLD_BR(7)                   \
  }

// O's dim atoms da0 .. da0 + n - 1 of rows rr .. rr + 7 at Oh with the open span's o folded in, `post` applied
// (nothing, or the normalisation) and written back, FOLD_NB atoms at a time: a batch's reads are issued together, so
// their latencies overlap, and only FOLD_NB blocks of the state are in registers beside the span's. n is a multiple
// of FOLD_NB.
#define FOLD_NB 4u
#define FOLD_RMW(rr, o, n, da0, Oh, post)                                                                     \
  _Pragma("unroll") for (uint fb = 0; fb < (n); fb += FOLD_NB) {                                              \
    float8 f[FOLD_NB];                                                                                        \
    _Pragma("unroll") for (uint fd = 0; fd < FOLD_NB; ++fd)                                                   \
      intel_sub_group_2d_block_read_32b_8r16x1c(FOLD_O_AT(Oh, (da0) + fb + fd, rr), (__private uint*)&f[fd]); \
    _Pragma("unroll") for (uint fd = 0; fd < FOLD_NB; ++fd) {                                                 \
      f[fd] = select(f[fd], FOLD_ADD(f[fd], bwf, (o)[fb + fd], bws), bsee) post;                              \
      intel_sub_group_2d_block_write_32b_8r16x1c(FOLD_O_AT(Oh, (da0) + fb + fd, rr), (__private uint*)&f[fd]); \
    }                                                                                                         \
  }

// The open span, starting at key js, is whole: fold (m, lsum, o[0 .. n)) of rows rr .. rr + 7 into their state - O's
// dim atoms da0 .. da0 + n - 1 at Oh (pf_o's head), M at Ms and, where `lown` (the sub-group that owns l), L at Ls
// (SLM, 16 floats each: lane l's slot l). A row that holds no key of the span keeps its state (its span accumulators
// are not numbers). M and L are folded and stored first, so m, lsum and the per-lane numbers are dead while O's
// atoms pass through the registers.
// Run by every lane of the sub-group (the conditions around it are the sub-group's).
#define FOLD_CLOSE(js, rr, m, lsum, o, n, da0, Oh, Ms, Ls, lown)                                              \
  {                                                                                                           \
    if ((js) == 0u) {                                                                                         \
      (Ms)[l] = fold_pick(m, l & 7u);                                                                         \
      if (lown) (Ls)[l] = fold_pick(lsum, l & 7u);                                                            \
      _Pragma("unroll") for (uint fd = 0; fd < (n); ++fd)                                                     \
        intel_sub_group_2d_block_write_32b_8r16x1c(FOLD_O_AT(Oh, (da0) + fd, rr), (__private uint*)&(o)[fd]); \
    } else {                                                                                                  \
      FOLD_ROW(js, rr, m, Ms)                                                                                 \
      (Ms)[l] = fsee ? fMn : fM;                                                                              \
      if (lown) {                                                                                             \
        const float fL = (Ls)[l];                                                                             \
        (Ls)[l] = fsee ? FOLD_ADD(fL, fwf, fold_pick(lsum, fr), fws) : fL;                                    \
      }                                                                                                       \
      FOLD_ROWS()                                                                                             \
      FOLD_RMW(rr, o, n, da0, Oh, )                                                                           \
    }                                                                                                         \
  }

// After the walk, js != 0: lsum becomes the rows' L with the last span folded in (the l owner).
#define FOLD_LFIN(js, rr, m, lsum, Ms, Ls)                                                                    \
  {                                                                                                           \
    FOLD_ROW(js, rr, m, Ms)                                                                                   \
    const float fL = (Ls)[l];                                                                                 \
    const float fl = fsee ? FOLD_ADD(fL, fwf, fold_pick(lsum, fr), fws) : fL;                                 \
    lsum.s0 = sub_group_broadcast(fl, 0u); lsum.s1 = sub_group_broadcast(fl, 1u);                             \
    lsum.s2 = sub_group_broadcast(fl, 2u); lsum.s3 = sub_group_broadcast(fl, 3u);                             \
    lsum.s4 = sub_group_broadcast(fl, 4u); lsum.s5 = sub_group_broadcast(fl, 5u);                             \
    lsum.s6 = sub_group_broadcast(fl, 6u); lsum.s7 = sub_group_broadcast(fl, 7u);                             \
  }

// After the walk: the last span folded into O's dim atoms da0 .. da0 + n - 1 of rows rr .. rr + 7 and the rows
// written normalised, inv = 1 / L.
#define FOLD_LAST(js, rr, m, o, n, da0, Oh, Ms, inv)                                                          \
  {                                                                                                           \
    if ((js) == 0u) {                                                                                         \
      _Pragma("unroll") for (uint fd = 0; fd < (n); ++fd) {                                                   \
        float8 f = (o)[fd] * (inv);                                                                           \
        intel_sub_group_2d_block_write_32b_8r16x1c(FOLD_O_AT(Oh, (da0) + fd, rr), (__private uint*)&f);       \
      }                                                                                                       \
    } else {                                                                                                  \
      FOLD_ROW(js, rr, m, Ms)                                                                                 \
      FOLD_ROWS()                                                                                             \
      FOLD_RMW(rr, o, n, da0, Oh, * (inv))                                                                    \
    }                                                                                                         \
  }
#endif  // FOLD
