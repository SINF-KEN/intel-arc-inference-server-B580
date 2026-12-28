// mrope.h - the Qwen family's multimodal rotary positions (M-RoPE: Qwen3.8-27B, Qwen4-35B-A3B) in the
// attention and indexer preps (attn.cl, kv8.cl, pf_attn_prep.cl, qwen4exp/q4_qsa.cl). Included by those sources under
// -DMROPE; they leave their text unchanged without it.
//
// A token has three rotary positions (t, h, w). The 32 frequencies of the 64-wide partial RoPE slice interleave the
// three axes (mrope_section [11, 11, 10]): frequency i takes its angle from axis h when i % 3 == 1 and i < MROPE_H_END
// (33), from axis w when i % 3 == 2 and i < MROPE_W_END (30), else from axis t. The cos / sin come from the same
// fp32 table the single-position kernels read, one row per axis, so a token whose three positions are equal reads that
// position's row and every value is the single-position kernel's.
//   -DMROPE=1       the decode, verify and wide forms: row p sits at p + ctrl[CTRL_SHIFT] (int32, runtime::Control::
//                   rope_shift) on every axis - a generated token, or a prompt token after the last image.
//                   With BATCH_ROWS (the rows of several requests) each row's own shift: word BROW_SHIFT of its
//                   row table entry (runtime::BatchRow::shift).
//   -DMROPE_ROWS=1  the prompt-pass forms (with MROPE): a last argument `rpos`, u32 [pos % MROPE_BLK + C][3], holds
//                   (t, h, w) of the tokens pos - pos % MROPE_BLK .. pos + C - 1 - the chunk's rows and the indexer's
//                   group start before the chunk (a compressed key is roped at its group's first token).
#pragma once
#if !defined(MROPE_H_END) || !defined(MROPE_W_END)
#error "mrope: MROPE_H_END and MROPE_W_END (the sections' ends over the 32 frequencies) must be defined"
#endif
#ifdef MROPE_ROWS
#ifndef MROPE_BLK
#error "mrope: MROPE_ROWS needs MROPE_BLK, the indexer's group size"
#endif
#endif

// the axis (0 t, 1 h, 2 w) frequency i reads
inline uint mrope_axis(uint i) { return i % 3 == 1 && i < MROPE_H_END ? 1 : i % 3 == 2 && i < MROPE_W_END ? 2 : 0; }
