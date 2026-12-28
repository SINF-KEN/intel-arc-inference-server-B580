#!/usr/bin/env python3
"""The M-RoPE twins of the Qwen family's attention preps (Qwen3.8-27B 24 / 4 heads, a tensor-parallel
Qwen3.8 card 12 / 2, Qwen4-35B-A3B 16 / 2 and 8 / 1, Qwen3.8-Flash-Next 24 / 2 and a tp card's 12 / 1) and of the Qwen4
engines' indexer prep (4 x 128 in both, so its `_MR` binaries are one set) (the `_MR` kernels: -DMROPE, -DMROPE_ROWS)
on the CPU through PoCL, against the same kernels built without the define and against a numpy model of transformers'
apply_rotary_pos_emb with the recomposed (interleaved M-RoPE) cos / sin.

Run (a throwaway container with PoCL and pyopencl; nothing is installed on the host; build/build.ninja names each
binary's -D defines, so configure once - `cmake -S . -B build -G Ninja` - and the kernels need not be built):

    docker build -t vis-pocl - <<'EOF'
    FROM ubuntu:24.04
    ENV DEBIAN_FRONTEND=noninteractive
    RUN apt-get update && apt-get install -y --no-install-recommends pocl-opencl-icd ocl-icd-libopencl1 \\
        python3-pyopencl python3-numpy && rm -rf /var/lib/apt/lists/*
    EOF
    docker run --rm --memory 6g -v <repo>:/repo:ro vis-pocl python3 /repo/tools/probe/mrope_pocl.py --repo /repo

Each case builds the source with the options ocloc gets for that binary (the -D set read from build/build.ninja;
-I points at the repo's src/kernels), launches it on random inputs and prints, per case, the largest difference and
whether the outputs are bit-equal:

  rows       the decode builds over a row table (`_ROWS`, BROW_SHIFT: each row its own position and shift, over a
             paged cache) against the numpy model with the row's position + shift
  identity   the `_MR` binary with every position equal to the index (decode: rope_shift 0; prompt pass: rpos = (t, t, t))
             against the binary built without the define: every output buffer, bit for bit
  shifted    decode with rope_shift -37: the row p reads table row p - 37 on every axis; the numpy model's
             (all three axes equal) output
  3D         prompt pass with image positions (s, s + row, s + col): the numpy model with the per-frequency axis
             gather; the chunk starts inside a group (pos % 4 = 2), the compressed key it completes is roped at its
             group's first token, an image token of the previous chunk (rpos row 0)

The numpy model spells the kernels' arithmetic (the work-group's tree sum, 1 / sqrt, bf16 rounding where the kernel
rounds, the product plus fma of the RoPE) with fp32 / fp64 numpy; cos / sin are the engine's fp32 table (computed in
double, rounded once), so a case is expected to match bit for bit or to a few fp32 ulps (the max error is printed).
The indexer's int4 form (`_I4H`) is only run for identity; its 3D case runs the same source without QSA_I4H (the rope
and the compressed key are the shared code; the model has no int4 packer). Exit 1 on any failure.
The prompt-pass writers' one-sub-group form (PREP_SG, their default) needs cl_intel_subgroups, which PoCL 5.0 has, and
the short / char 1D block reads and writes, which it lacks: EMU_SHORT spells those per lane in front of the source.
Each writer is launched at its compiled work-group size (16 for that form, 256 for the work-group one).
"""
import argparse
import re
import sys

import numpy as np
import pyopencl as cl

ROT_HALF = 32
THETA = 1e7
SECTIONS = (11, 11, 10)

# cl_intel_subgroups_short / _char's 1D block reads and writes, which PoCL 5.0 lacks: lane l's value k at p[l + 16 k]
EMU_SHORT = """
inline ushort8 intel_sub_group_block_read_us8(const __global ushort* p) {
  ushort b[8]; const uint l = get_sub_group_local_id();
  for (uint k = 0; k < 8; ++k) b[k] = p[l + 16 * k];
  return vload8(0, b);
}
inline void intel_sub_group_block_write_us8(__global ushort* p, ushort8 v) {
  ushort b[8]; vstore8(v, 0, b); const uint l = get_sub_group_local_id();
  for (uint k = 0; k < 8; ++k) p[l + 16 * k] = b[k];
}
inline uchar8 intel_sub_group_block_read_uc8(const __global uchar* p) {
  uchar b[8]; const uint l = get_sub_group_local_id();
  for (uint k = 0; k < 8; ++k) b[k] = p[l + 16 * k];
  return vload8(0, b);
}
inline void intel_sub_group_block_write_uc16(__global uchar* p, uchar16 v) {
  uchar b[16]; vstore16(v, 0, b); const uint l = get_sub_group_local_id();
  for (uint k = 0; k < 16; ++k) p[l + 16 * k] = b[k];
}
"""


def wg_of(c, k):
    """A kernel's compiled work-group size (reqd_work_group_size): 16 for the writers' PREP_SG form, 256 otherwise."""
    return k.get_work_group_info(cl.kernel_work_group_info.COMPILE_WORK_GROUP_SIZE, c.q.device)[0] or 256


def sfx(qh, kvh):
    """kernels::fa_suffix: the default 24 / 4 shape has none."""
    return "" if (qh, kvh) == (24, 4) else f"_Q{qh}KV{kvh}"


def mr_of(name):
    """The M-RoPE twin's name: `_MR` after the shape suffix (kernels::attn_prep_variant's `mr`)."""
    return re.sub(r"^(attn_prep_M\d+|pf_attn_prep_(?:q16|kv8)(?:_I8S)?)(_Q\d+KV\d+)?(.*)$", r"\1\2_MR\3", name)


def ninja_options(ninja, name):
    """The -options string and -file of the ocloc command that builds binary `name`."""
    m = re.search(r"-file (\S+) -device \S+ -output " + re.escape(name) + r" -output_no_suffix .*?-options \\?\"([^\"]*)\\?\"", ninja)
    if not m:
        sys.exit(f"{name}: no ocloc command in build.ninja (configure the repo: cmake -S . -B build -G Ninja)")
    return m.group(1), m.group(2)


class Ctx:
    def __init__(self, repo, ninja):
        self.repo, self.ninja = repo, ninja
        self.ctx = cl.create_some_context(interactive=False)
        self.q = cl.CommandQueue(self.ctx)
        self.cache = {}

    def build(self, name, drop=(), add=()):
        """Binary `name`'s source with its -D set; drop / add edit the set. A name without a binary of its own (tp's
        Q8KV1 attention prep exists only as the _MR twin) builds the _MR one with the M-RoPE defines dropped."""
        if f" -output {name} " not in self.ninja:
            twin = re.sub(r"(Q\d+KV\d+)", r"\1_MR", name, count=1)
            if twin == name or f" -output {twin} " not in self.ninja:
                sys.exit(f"{name}: no ocloc command in build.ninja, for it or an _MR twin")
            return self.build(twin, tuple(drop) + ("-DMROPE=1", "-DMROPE_ROWS=1"), add)
        key = (name, tuple(drop), tuple(add))
        if key not in self.cache:
            src, opts = ninja_options(self.ninja, name)
            o = [x for x in opts.split() if x != "-cl-fp32-correctly-rounded-divide-sqrt"]
            o = [x.replace("-Isrc/kernels", f"-I{self.repo}/src/kernels") for x in o if x not in drop] + list(add)
            # the score kernel's int4 DPAS builtin is Intel's: a stub lets the file build (the score kernel is not run)
            o.append("-Dintel_sub_group_i4_i4_matrix_mad_k64(a,b,c)=(c)")
            text = open(f"{self.repo}/{src}").read()
            if "intel_sub_group_block_write_us8" in text or "intel_sub_group_block_read_us8" in text:
                text = EMU_SHORT + text
            prog = cl.Program(self.ctx, text).build(options=" ".join(o + ["-cl-fp32-correctly-rounded-divide-sqrt"]))
            self.cache[key] = (prog, dict(x[2:].split("=") if "=" in x else (x[2:], "1") for x in o if x.startswith("-D")))
        return self.cache[key]

    def buf(self, arr):
        return cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(arr))

    def read(self, b, like):
        out = np.empty_like(like)
        cl.enqueue_copy(self.q, out, b)
        return out


def rope_table(max_len):
    """fp32 [max_len][2][32]: cos then sin of p * theta^(-2i/64), computed in double and rounded once (the loader's)."""
    inv = THETA ** (-np.arange(ROT_HALF, dtype=np.float64) * 2 / (2 * ROT_HALF))
    ang = np.arange(max_len, dtype=np.float64)[:, None] * inv[None, :]
    return np.stack([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)


def axis_of(i):
    """HF's apply_interleaved_mrope: frequency i reads axis h when i % 3 == 1 and i < 33, w when i % 3 == 2 and i < 30."""
    return 1 if i % 3 == 1 and i < 3 * SECTIONS[1] else 2 if i % 3 == 2 and i < 3 * SECTIONS[2] else 0


def bf16_round(x):
    """rne to bf16, as the kernels' rne_bf16, returned as float32 values."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u >> np.uint64(16)) & np.uint64(1)) + np.uint64(0x7FFF)
    return (((u + r) >> np.uint64(16)).astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_bits(x):
    """the bf16 words of rne_bf16(x)"""
    return (bf16_round(x).view(np.uint32) >> 16).astype(np.uint16)


def tree_sum(v):
    """The work-group's tree: red[i] += red[i + stride], stride halving. v: float32 [..., n] (n a power of two)."""
    v = v.copy()
    s = v.shape[-1] // 2
    while s:
        v[..., :s] = v[..., :s] + v[..., s:2 * s]
        s //= 2
    return v[..., 0]


def fma_round(a, b, c):
    """fp32 fma(a, b, c): the exact product and sum in double, rounded once."""
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)


def cs_rows(table, pos3):
    """[n][2][32] cos / sin with frequency i from the row of axis_of(i): the recomposed M-RoPE cos / sin."""
    ax = np.array([axis_of(i) for i in range(ROT_HALF)])
    p = pos3[:, ax]                       # [n][32]
    cos = table[p, 0, np.arange(ROT_HALF)[None, :]]
    sin = table[p, 1, np.arange(ROT_HALF)[None, :]]
    return cos, sin


def model_attn_prep(qkv, small, table, pos3, q_heads, kv_heads, qnorm_off, knorm_off, hd=256):
    """attn_prep / pf_attn_prep: per row, head -> (rope'd fp32 head [rows][heads][256], bf16 k bits, bf16 v bits)."""
    rows = qkv.shape[0]
    k_off = 2 * q_heads * hd
    v_off = k_off + kv_heads * hd
    cos, sin = cs_rows(table, pos3)
    q = np.zeros((rows, q_heads, hd), np.float32)
    k = np.zeros((rows, kv_heads, hd), np.float32)
    for kind, heads in (("q", q_heads), ("k", kv_heads)):
        for h in range(heads):
            base = h * 2 * hd if kind == "q" else k_off + h * hd
            x = bf16_round(qkv[:, base:base + hd])
            sq = tree_sum(x * x)
            rstd = np.float32(1.0) / np.sqrt(sq / np.float32(hd) + np.float32(1e-6))
            nw = small[(qnorm_off if kind == "q" else knorm_off):][:hd]
            nrm = bf16_round(x * rstd[:, None] * nw[None, :])
            out = nrm.copy()
            lo, hi = nrm[:, :ROT_HALF], nrm[:, ROT_HALF:2 * ROT_HALF]
            t1 = hi * sin
            out[:, :ROT_HALF] = fma_round(lo, cos, -t1)
            t2 = lo * sin
            out[:, ROT_HALF:2 * ROT_HALF] = fma_round(hi, cos, t2)
            (q if kind == "q" else k)[:, h] = out
    v = qkv[:, v_off:v_off + kv_heads * hd].reshape(rows, kv_heads, hd)
    return q, bf16_bits(k), bf16_bits(v)


def image_positions(start, text_before, rows_, cols_, total):
    """(t, h, w) of tokens [0, total): text at the index, then a rows_ x cols_ image from token `text_before`, then text
    continuing at s + max(rows_, cols_) (the delta <= 0 of the tokens after the image)."""
    pos = []
    for t in range(total):
        if t < text_before:
            pos.append((t, t, t))
        elif t < text_before + rows_ * cols_:
            r, c = divmod(t - text_before, cols_)
            pos.append((text_before, text_before + r, text_before + c))
        else:
            p = text_before + max(rows_, cols_) + (t - text_before - rows_ * cols_)
            pos.append((p, p, p))
    return np.array(pos, np.uint32)


class Report:
    def __init__(self):
        self.failed = 0

    def row(self, what, ok, note):
        print(f"  {'ok  ' if ok else 'FAIL'} {what}: {note}")
        self.failed += 0 if ok else 1


def compare(rep, what, got, want, allow_ulps=0):
    """bit-equal, or (floats) within allow_ulps fp32 ulps of the model; returns the printed note."""
    if got.dtype == np.float32:
        eq = int((got.view(np.uint32) == want.view(np.uint32)).sum())
        diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
        ulp = diff / np.maximum(np.spacing(np.abs(want).astype(np.float32)).astype(np.float64), 1e-45)
        note = f"{eq}/{got.size} bit-equal, max abs err {diff.max():.3g}, max {ulp.max():.3g} ulp"
        rep.row(what, eq == got.size or (allow_ulps and ulp.max() <= allow_ulps), note)
    else:
        eq = int((got == want).sum())
        rep.row(what, eq == got.size, f"{eq}/{got.size} bit-equal")


def decode_prep_case(c, rep, qh, kvh, m_rows, pos, shift, rng, tag, paged=False):
    name = f"attn_prep_M{m_rows}{sfx(qh, kvh)}" + ("_PG2048" if paged else "")
    mr = mr_of(name)
    hd = 256
    qkv_n = 2 * qh * hd + 2 * kvh * hd
    max_len = 1024
    table = rope_table(max_len)
    small = rng.standard_normal(1024).astype(np.float32) * 0.5 + 1.0
    qkv_s = int(c.build(name)[1].get("QKV_S", 2))   # split-K slices of the fused GEMV: [QKV_S][M][QKV_N], summed in order
    qkv = (rng.standard_normal((qkv_s, m_rows, qkv_n)) * 2).astype(np.float32)
    qkv_sum = qkv[0].copy()
    for sl in qkv[1:]:
        qkv_sum = qkv_sum + sl
    outs = {}
    for variant, sh in ((name, None), (mr, shift)):
        prog, defs = c.build(variant)
        ctrl = np.zeros(208, np.uint32)
        ctrl[int(defs["CTRL_POS"])] = pos
        ctrl[int(defs["CTRL_NACT"])] = m_rows
        if sh is not None:
            ctrl[int(defs["CTRL_SHIFT"])] = np.uint32(np.int32(sh))
        aq = np.zeros((m_rows, qh, hd), np.float32)
        ag = np.zeros((m_rows, qh, hd), np.float32)
        kk = np.zeros((max_len, kvh, hd), np.uint16)
        kv = np.zeros((max_len, kvh, hd), np.uint16)
        bufs = [c.buf(x) for x in (ctrl, qkv, small, table, aq, ag, kk, kv)]
        if paged:   # the identity page table over the first page
            bufs.append(c.buf(np.zeros(1, np.uint32)))
        k = cl.Kernel(prog, "attn_prep")
        k.set_args(*bufs)
        cl.enqueue_nd_range_kernel(c.q, k, (256 * (qh + kvh), m_rows), (256, 1))
        c.q.finish()
        outs[variant] = [c.read(b, a) for b, a in zip(bufs[4:], (aq, ag, kk, kv))]
    q, kb, vb = model_attn_prep(qkv_sum, small, table, np.stack([np.arange(pos, pos + m_rows) + (shift or 0)] * 3, 1).astype(np.int64),
                                qh, kvh, int(defs.get("QNORM_OFF", 0)), int(defs.get("KNORM_OFF", 256)))
    base, got = outs[name], outs[mr]
    if shift == 0:
        for what, a, b in zip(("attn_q", "attn_gate", "kv_k", "kv_v"), got, base):
            compare(rep, f"{tag} {mr} identity {what}", a, b)
    compare(rep, f"{tag} {mr} shift {shift} attn_q vs numpy", got[0], q, allow_ulps=2)
    kk_got = got[2][pos:pos + m_rows]
    compare(rep, f"{tag} {mr} shift {shift} kv_k vs numpy", kk_got, kb)
    compare(rep, f"{tag} {mr} shift {shift} kv_v vs numpy", got[3][pos:pos + m_rows], vb)


def rows_prep_case(c, rep, qh, kvh, m_rows, rng, kv8=False):
    """The row-table decode build over a paged cache: row m at position pm[m] of a slot whose first KV position is
    kvb[m], roped at pm + shift[m] (BROW_SHIFT). Identity: every shift 0 is the plain `_ROWS_PG2048` binary's bits.
    Shifted: the numpy model with the row's own position + shift (bf16 KV), or the plain binary's rows at pm + shift
    (int8 KV: q and the K row and scale it wrote)."""
    name = f"attn_prep_M{m_rows}{sfx(qh, kvh)}{'_KV8' if kv8 else ''}_ROWS_PG2048"
    mr = mr_of(name)
    hd, max_len = 256, 1024
    qkv_n = 2 * qh * hd + 2 * kvh * hd
    table = rope_table(max_len)
    small = rng.standard_normal(1024).astype(np.float32) * 0.5 + 1.0
    base_defs, mr_defs = c.build(name)[1], c.build(mr)[1]
    qkv_s = int(base_defs.get("QKV_S", 2))
    qkv = (rng.standard_normal((qkv_s, m_rows, qkv_n)) * 2).astype(np.float32)
    qkv_sum = qkv[0].copy()
    for sl in qkv[1:]:
        qkv_sum = qkv_sum + sl
    pm = np.array([301 + 17 * m for m in range(m_rows)], np.uint32)
    kvb = np.array([0 if m % 2 == 0 else 512 for m in range(m_rows)], np.uint32)   # a slot's first KV position
    pm = np.where(kvb == 0, pm, pm - 301 + 5).astype(np.uint32)                    # (slot at 512: positions from 5)
    shifts = np.array([-37, 0, 120, -50, 64, -1, 7, -20][:m_rows], np.int64)

    def run(variant, pos_rows, shift_rows):
        prog, defs = c.build(variant)
        words = int(defs["BROW_WORDS"])
        rows = np.zeros((m_rows, words), np.uint32)
        rows[:, int(defs["BROW_POS"])] = pos_rows
        rows[:, int(defs["BROW_KVB"])] = kvb
        if "BROW_SHIFT" in defs:
            rows[:, int(defs["BROW_SHIFT"])] = shift_rows.astype(np.int32).view(np.uint32)
        ctrl = np.zeros(208, np.uint32)
        ctrl[int(defs["CTRL_NACT"])] = m_rows
        aq = np.zeros((m_rows, qh, hd), np.float32)
        ag = np.zeros((m_rows, qh, hd), np.float32)
        if kv8:
            outs = [aq, ag, np.zeros((max_len, kvh, hd), np.int8), np.zeros((max_len, kvh, hd), np.int8),
                    np.zeros((max_len, kvh, 8), np.uint16), np.zeros((max_len, kvh, 8), np.uint16)]
        else:
            outs = [aq, ag, np.zeros((max_len, kvh, hd), np.uint16), np.zeros((max_len, kvh, hd), np.uint16)]
        bufs = [c.buf(x) for x in (ctrl, qkv, small, table)] + [c.buf(x) for x in outs]
        bufs += [c.buf(rows), c.buf(np.zeros(1, np.uint32))]   # the row table, the identity page table
        k = cl.Kernel(prog, "attn_prep_kv8" if kv8 else "attn_prep")
        k.set_args(*bufs)
        cl.enqueue_nd_range_kernel(c.q, k, (256 * (qh + kvh), m_rows), (256, 1))
        c.q.finish()
        return [c.read(b, a) for b, a in zip(bufs[4:4 + len(outs)], outs)]

    zero = np.zeros(m_rows, np.int64)
    base, ident = run(name, pm, zero), run(mr, pm, zero)
    for what, a, b in zip(("attn_q", "attn_gate", "kv_k", "kv_v") + (("k_scale", "v_scale") if kv8 else ()), ident, base):
        compare(rep, f"rows {mr} identity {what}", a, b)
    got = run(mr, pm, shifts)
    slots = kvb + pm
    if kv8:   # the plain binary's rows at pm + shift
        want = run(name, (pm.astype(np.int64) + shifts).astype(np.uint32), zero)
        wslots = kvb + (pm.astype(np.int64) + shifts).astype(np.uint32)
        compare(rep, f"rows {mr} shifted attn_q vs the plain build at pm + shift", got[0], want[0])
        for what, i in (("kv_k", 2), ("k_scale", 4)):
            ok = all((got[i][slots[m]] == want[i][wslots[m]]).all() for m in range(m_rows))
            rep.row(f"rows {mr} shifted {what} vs the plain build at pm + shift", ok, "bit-equal" if ok else "differs")
        return
    q = np.zeros((m_rows, qh, hd), np.float32)
    kb = np.zeros((m_rows, kvh, hd), np.uint16)
    vb = np.zeros((m_rows, kvh, hd), np.uint16)
    for m in range(m_rows):   # each row on its own: its position + shift on every axis
        p3 = np.array([[int(pm[m]) + int(shifts[m])] * 3], np.int64)
        qm, km, vm = model_attn_prep(qkv_sum[m:m + 1], small, table, p3, qh, kvh, int(mr_defs.get("QNORM_OFF", 0)),
                                     int(mr_defs.get("KNORM_OFF", 256)))
        q[m], kb[m], vb[m] = qm[0], km[0], vm[0]
    compare(rep, f"rows {mr} shifted attn_q vs numpy", got[0], q, allow_ulps=2)
    compare(rep, f"rows {mr} shifted kv_k vs numpy", np.stack([got[2][slots[m]] for m in range(m_rows)]), kb)
    compare(rep, f"rows {mr} shifted kv_v vs numpy", np.stack([got[3][slots[m]] for m in range(m_rows)]), vb)


def prompt_prep_case(c, rep, qh, kvh, rows_n, pos, pos3, rng, tag, name_base="pf_attn_prep_q16", paged=False):
    name = f"{name_base}{sfx(qh, kvh)}" + ("_PG2048" if paged else "")
    mr = mr_of(name)
    hd = 256
    qkv_n = 2 * qh * hd + 2 * kvh * hd
    max_len = 1024
    table = rope_table(max_len)
    small = rng.standard_normal(1024).astype(np.float32) * 0.5 + 1.0
    qkv = (rng.standard_normal((rows_n, qkv_n)) * 2).astype(np.float32)
    lo = pos - pos % 4
    ident = np.stack([np.arange(lo, pos + rows_n)] * 3, 1).astype(np.uint32)
    outs = {}
    for variant, rpos in ((name, None), (mr, pos3), (mr + "/ident", ident)):
        prog, defs = c.build(variant.split("/")[0])
        ctrl = np.zeros(208, np.uint32)
        ctrl[int(defs["CTRL_POS"])] = pos
        ctrl[int(defs["CTRL_NACT"])] = rows_n
        aq = np.zeros((rows_n, qh, hd), np.uint16 if int(defs.get("Q_BF16", 0)) else np.float32)   # Q_BF16: bf16 q, no gate
        ag = np.zeros((rows_n, qh, hd), np.float32)
        kk = np.zeros((max_len, kvh, hd), np.uint16)
        kv = np.zeros((max_len, kvh, hd), np.uint16)
        bufs = [c.buf(x) for x in (ctrl, qkv, small, table, aq, ag, kk, kv)]
        if paged:   # the identity page table over the first page
            bufs.append(c.buf(np.zeros(1, np.uint32)))
        if rpos is not None:
            bufs.append(c.buf(rpos))
        k = cl.Kernel(prog, "pf_attn_prep")
        k.set_args(*bufs)
        wg = wg_of(c, k)
        cl.enqueue_nd_range_kernel(c.q, k, (wg * (qh + kvh), rows_n), (wg, 1))
        c.q.finish()
        outs[variant] = [c.read(b, a) for b, a in zip(bufs[4:8], (aq, ag, kk, kv))]
    base, ident_out, got = outs[name], outs[mr + "/ident"], outs[mr]
    for what, a, b in zip(("attn_q", "kv_k", "kv_v"), (ident_out[0],) + tuple(ident_out[2:]), (base[0],) + tuple(base[2:])):
        compare(rep, f"{tag} {mr} identity {what}", a, b)
    q, kb, vb = model_attn_prep(qkv, small, table, pos3[pos - lo:].astype(np.int64), qh, kvh,
                                int(defs.get("QNORM_OFF", 0)), int(defs.get("KNORM_OFF", 256)))
    compare(rep, f"{tag} {mr} 3D attn_q vs numpy", got[0], bf16_bits(q) if got[0].dtype == np.uint16 else q, allow_ulps=2)
    compare(rep, f"{tag} {mr} 3D kv_k vs numpy", got[2][pos:pos + rows_n], kb)
    compare(rep, f"{tag} {mr} 3D kv_v vs numpy", got[3][pos:pos + rows_n], vb)


def kv8_run(c, variant, qh, kvh, rows_n, pos, qkv, small, table, rpos=None, shift=None, pf=False):
    """One launch of the int8-KV writer (kv8.cl); every output buffer back, as the arguments its defines give it."""
    prog, defs = c.build(variant)
    hd, max_len = 256, 1024
    ctrl = np.zeros(208, np.uint32)
    ctrl[int(defs["CTRL_POS"])] = pos
    ctrl[int(defs["CTRL_NACT"])] = rows_n
    if shift is not None and "CTRL_SHIFT" in defs:   # the prompt pass's positions come from rpos
        ctrl[int(defs["CTRL_SHIFT"])] = np.uint32(np.int32(shift))
    outs = [np.zeros((rows_n, qh, hd), np.float32), np.zeros((rows_n, qh, hd), np.float32),
            np.zeros((max_len, kvh, hd), np.int8), np.zeros((max_len, kvh, hd), np.int8),
            np.zeros((max_len, kvh, 8), np.uint16), np.zeros((max_len, kvh, 8), np.uint16)]
    if int(defs.get("KV8_I8S", 0)):
        outs.append(np.zeros((rows_n, qh, 8), np.float32))
    bufs = [c.buf(x) for x in (ctrl, qkv, small, table)] + [c.buf(x) for x in outs]
    if "KV_PAGED" in defs:   # the identity page table over the first page
        bufs.append(c.buf(np.zeros(1, np.uint32)))
    if rpos is not None:
        bufs.append(c.buf(rpos))
    k = cl.Kernel(prog, "attn_prep_kv8")
    k.set_args(*bufs)
    wg = wg_of(c, k)
    cl.enqueue_nd_range_kernel(c.q, k, (wg * (qh + kvh), rows_n), (wg, 1))
    c.q.finish()
    return [c.read(b, a) for b, a in zip(bufs[4:4 + len(outs)], outs)]


def kv8_case(c, rep, name, qh, kvh, rows_n, pos, rng, pf):
    """The int8-KV writer: the _MR twin at identity positions is the base binary's bits; at a uniform shift (decode:
    rope_shift -37; prompt pass: rpos = index - 37 on every axis) its q is the base binary's q at pos - 37."""
    hd = 256
    qkv_n = 2 * qh * hd + 2 * kvh * hd
    defs = c.build(name)[1]
    qkv_s = 1 if pf else int(defs.get("QKV_S", 2))
    qkv = (rng.standard_normal((qkv_s, rows_n, qkv_n)) * 2).astype(np.float32)
    small = (rng.standard_normal(1024) * 0.5 + 1.0).astype(np.float32)
    table = rope_table(1024)
    lo = pos - pos % 4
    mr = mr_of(name)
    ident = np.stack([np.arange(lo, pos + rows_n)] * 3, 1).astype(np.uint32)
    # the int8-q form (I8S) quantises q in the kernel: its attn_q bytes differ run to run under PoCL on the base binary
    # too, so what is compared there is q_scale (the amax of the roped q) in q's place
    qi = 6 if int(defs.get("KV8_I8S", 0)) else 0
    skip = 0 if qi == 0 else 1   # buffers compared for identity: all but attn_q
    base = kv8_run(c, name, qh, kvh, rows_n, pos, qkv, small, table)
    got = kv8_run(c, mr, qh, kvh, rows_n, pos, qkv, small, table, rpos=ident if pf else None, shift=0)
    ok = all((a == b).all() for a, b in list(zip(base, got))[skip:])
    rep.row(f"{mr} identity ({len(base) - skip} buffers)", ok, "bit-equal" if ok else "differs")
    shifted_base = kv8_run(c, name, qh, kvh, rows_n, pos - 37, qkv, small, table)
    sh = kv8_run(c, mr, qh, kvh, rows_n, pos, qkv, small, table, rpos=(ident - 37) if pf else None, shift=-37)
    ok = (sh[qi] == shifted_base[qi]).all()
    rep.row(f"{mr} shift -37 {'q_scale' if qi else 'q'} == base's at pos - 37", ok, "bit-equal" if ok else "differs")


# --- the indexer ---------------------------------------------------------------------------------------------------

def model_norm_rope(x, w, cos, sin):
    """q4_qsa norm_rope: x [128] (bf16 values), cos / sin [32] fp32 -> bf16 values [128]."""
    rf = bf16_round
    x = rf(x)
    sq = tree_sum(x * x)
    rstd = np.float32(1.0) / np.sqrt(sq / np.float32(128) + np.float32(1e-6))
    v = rf(x * rstd * w)
    c, s = rf(cos), rf(sin)
    o = v.copy()
    rot = np.concatenate([-v[ROT_HALF:2 * ROT_HALF], v[:ROT_HALF]])
    o[:2 * ROT_HALF] = rf(rf(v[:2 * ROT_HALF] * np.tile(c, 2)) + rf(rot * np.tile(s, 2)))
    return o


def run_qsa(c, rep, base, mr, m_rows, pos, rpos, shift, rng, tag, pf, i4h_identity=True):
    max_len = 1024
    table = rope_table(max_len)
    idx_ld = 768 if pf else 640
    small = (rng.standard_normal(1024) * 0.5 + 1.0).astype(np.float32)
    idx_f32 = (rng.standard_normal((m_rows, idx_ld)) * 2).astype(np.float32)
    tail = rng.integers(0, 0x4000, size=(8, 128), dtype=np.uint16) | np.uint16(0x3000)
    results = {}
    for variant, i4h, rp, sh in ((base, False, None, None), (mr, False, rpos, shift), (base, True, None, None),
                                 (mr, True, "ident", 0)):
        prog, defs = c.build(variant, drop=() if i4h else ("-DQSA_I4H=1",))
        ctrl = np.zeros(208, np.uint32)
        ctrl[int(defs["CTRL_POS"])] = pos
        ctrl[int(defs["CTRL_NACT"])] = m_rows
        if "CTRL_SHIFT" in defs:
            ctrl[int(defs["CTRL_SHIFT"])] = np.uint32(np.int32(sh or 0))
        if isinstance(rp, str):   # identity positions: the prompt pass's table (t, t, t); the decode form has none
            lo = pos - pos % 4
            rp = np.stack([np.arange(lo, pos + m_rows)] * 3, 1).astype(np.uint32) if "MROPE_ROWS" in defs else None
        if i4h:
            idxq = np.zeros((m_rows, 4 * 128 * 4), np.uint8)   # a row's footprint (I4_ROW_BYTES)
            keys = np.zeros((max_len // 4, 128 // 2 + 8), np.uint8)
        else:
            idxq = np.zeros((m_rows, 4, 128), np.float32)
            keys = np.zeros((max_len // 4, 128), np.uint16)
        tl = tail.copy()
        bufs = [c.buf(x) for x in (ctrl, idx_f32, small, table, idxq, tl, keys)]
        if rp is not None:
            bufs.append(c.buf(rp))
        k = cl.Kernel(prog, "q4_qsa_prep")
        k.set_args(*bufs)
        cl.enqueue_nd_range_kernel(c.q, k, (128 * 5, m_rows), (128, 1))
        c.q.finish()
        results[(variant, i4h)] = (c.read(bufs[4], idxq), c.read(bufs[6], keys), c.read(bufs[5], tl))
    # identity: the i4h forms, then the fp32 forms, bitwise
    a, b = results[(base, True)], results[(mr, True)]
    for what, x, y in zip(("idx_q", "idx_keys", "tail"), a, b):
        compare(rep, f"{tag} {mr} int4 identity {what}", y, x)
    a, b = results[(base, False)], results[(mr, False)]
    # model of the 3D (or shifted) forms
    ax_rows = rpos if rpos is not None else None
    lo = pos - pos % 4

    def at(p):   # (t, h, w) of token p
        if ax_rows is not None:
            return ax_rows[p - lo].astype(np.int64)
        return np.array([p + shift] * 3, np.int64)

    want_q = np.zeros((m_rows, 4, 128), np.float32)
    keys_want = {}
    for m in range(m_rows):
        p = pos + m
        cos, sin = cs_rows(table, at(p)[None, :])
        for h in range(4):
            want_q[m, h] = model_norm_rope(idx_f32[m, h * 128:(h + 1) * 128], small[512:640], cos[0], sin[0])
        if (p + 1) % 4 == 0:
            blk = (p + 1) // 4 - 1
            k4 = []
            for j in range(4):
                q_ = blk * 4 + j
                k4.append(bf16_round(idx_f32[q_ - pos, 512:640]) if q_ >= pos else
                          (tail[q_ % 8].astype(np.uint32) << 16).view(np.float32))
            mean = bf16_round((((k4[0] + k4[1]) + k4[2]) + k4[3]) / np.float32(4.0))
            gs = at(blk * 4)
            cos, sin = cs_rows(table, gs[None, :])
            keys_want[blk] = bf16_bits(model_norm_rope(mean, small[640:768], cos[0], sin[0]))
    compare(rep, f"{tag} {mr} idx_q vs numpy", b[0], want_q, allow_ulps=0)
    ok = all((b[1][blk] == v).all() for blk, v in keys_want.items())
    rep.row(f"{tag} {mr} compressed keys vs numpy", ok, f"{len(keys_want)} key(s) bit-equal" if ok else "mismatch")
    if shift == 0 and rpos is None:
        for what, x, y in zip(("idx_q", "idx_keys", "tail"), a, b):
            compare(rep, f"{tag} {mr} identity {what}", y, x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="the repo (with build/build.ninja configured)")
    ap.add_argument("--ninja", default=None, help="build.ninja (default <repo>/build/build.ninja)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    ninja = open(a.ninja or f"{a.repo}/build/build.ninja").read()
    c = Ctx(a.repo, ninja)
    rng = np.random.default_rng(a.seed)
    rep = Report()

    print("decode / verify attention prep (attn.cl):")
    q4_shapes = ((16, 2), (8, 1), (24, 2), (12, 1))   # the Qwen4 engines' (Qwen4-35B-A3B, Qwen3.8-Flash-Next)
    for qh, kvh in ((24, 4), (16, 2), (12, 2), (8, 1), (24, 2), (12, 1)):
        # 16: the Qwen4 engines' wide verify list's binary
        for m_rows in (1, 4, 16) if (qh, kvh) in q4_shapes else (1, 4):
            decode_prep_case(c, rep, qh, kvh, m_rows, 301, 0, rng, "identity")
            decode_prep_case(c, rep, qh, kvh, m_rows, 301, -37, rng, "shifted")
    for qh, kvh in ((24, 4), (16, 2), (12, 2)):   # over a slot's KV pages
        decode_prep_case(c, rep, qh, kvh, 2, 301, 0, rng, "paged identity", paged=True)
        decode_prep_case(c, rep, qh, kvh, 2, 301, -37, rng, "paged shifted", paged=True)

    print("decode / verify attention prep over a row table (attn.cl `_ROWS`, one request's shift a row):")
    # the row-table builds are runtime::Engine's (Qwen3.8-27B's 24 / 4 and its tp card's 12 / 2)
    for qh, kvh, m_rows in ((24, 4, 2), (24, 4, 5), (12, 2, 8)):
        rows_prep_case(c, rep, qh, kvh, m_rows, rng)

    print("prompt-pass attention prep (pf_attn_prep.cl), a chunk that starts inside an image:")
    # 5 text tokens, a 6 x 5 merged-grid image, text after; the chunk is rows [258, 258 + 70)
    pos, rows_n = 258, 70
    p3 = image_positions(0, 250, 6, 5, pos + rows_n)[pos - pos % 4:]
    for qh, kvh in ((24, 4), (16, 2), (12, 2), (8, 1), (24, 2), (12, 1)):
        prompt_prep_case(c, rep, qh, kvh, rows_n, pos, p3, rng, "3D")
    for qh, kvh in ((24, 4), (12, 2)):   # over a slot's KV pages
        prompt_prep_case(c, rep, qh, kvh, rows_n, pos, p3, rng, "paged 3D", paged=True)
    # a text chunk: 3D positions with every axis equal to the index (a request that has images elsewhere)
    for qh, kvh in ((24, 4), (16, 2), (24, 2)):
        prompt_prep_case(c, rep, qh, kvh, 40, 100, np.stack([np.arange(100, 140)] * 3, 1).astype(np.uint32), rng,
                         "text")

    print("int8-KV writers (kv8.cl):")
    for qh, kvh in ((24, 4), (16, 2), (12, 2)):
        kv8_case(c, rep, f"attn_prep_M1{sfx(qh, kvh)}_KV8", qh, kvh, 1, 301, rng, False)
        kv8_case(c, rep, f"attn_prep_M4{sfx(qh, kvh)}_KV8", qh, kvh, 4, 301, rng, False)
        kv8_case(c, rep, f"attn_prep_M2{sfx(qh, kvh)}_KV8_PG2048", qh, kvh, 2, 301, rng, False)
        kv8_case(c, rep, f"pf_attn_prep_kv8{sfx(qh, kvh)}", qh, kvh, 70, 258, rng, True)
        kv8_case(c, rep, f"pf_attn_prep_kv8{sfx(qh, kvh)}_PG2048", qh, kvh, 70, 258, rng, True)
        if (qh, kvh) != (16, 2):   # the 16 / 2 int8 KV prompt pass has no int8-q form
            kv8_case(c, rep, f"pf_attn_prep_kv8_I8S{sfx(qh, kvh)}", qh, kvh, 70, 258, rng, True)
            kv8_case(c, rep, f"pf_attn_prep_kv8_I8S{sfx(qh, kvh)}_PG2048", qh, kvh, 70, 258, rng, True)
    kv8_case(c, rep, "pf_attn_prep_kv8_Q16KV2_I8S", 16, 2, 70, 258, rng, True)   # Qwen4-35B-A3B's int8-q form
    for qh, kvh in ((24, 2), (12, 1)):   # Flash-Next's, one card and a tp card
        kv8_case(c, rep, f"attn_prep_M1_Q{qh}KV{kvh}_KV8", qh, kvh, 1, 301, rng, False)
        kv8_case(c, rep, f"attn_prep_M4_Q{qh}KV{kvh}_KV8", qh, kvh, 4, 301, rng, False)
        kv8_case(c, rep, f"attn_prep_M16_Q{qh}KV{kvh}_KV8", qh, kvh, 16, 301, rng, False)
        kv8_case(c, rep, f"pf_attn_prep_kv8_Q{qh}KV{kvh}", qh, kvh, 70, 258, rng, True)
        kv8_case(c, rep, f"pf_attn_prep_kv8_Q{qh}KV{kvh}_I8S", qh, kvh, 70, 258, rng, True)
    for qh, kvh, m_rows in ((24, 4, 2), (12, 2, 4)):
        rows_prep_case(c, rep, qh, kvh, m_rows, rng, kv8=True)

    print("indexer prep (q4_qsa.cl), decode and prompt-pass forms (Flash-Next's binaries are these):")
    run_qsa(c, rep, "q4_qsa_M1_T512_W1024_I4H", "q4_qsa_M1_T512_W1024_MR_I4H", 1, 303, None, -37, rng, "decode shifted", False)
    run_qsa(c, rep, "q4_qsa_M1_T512_W1024_I4H", "q4_qsa_M1_T512_W1024_MR_I4H", 1, 303, None, 0, rng, "decode identity", False)
    run_qsa(c, rep, "q4_qsa_M4_T512_W1024_I4H", "q4_qsa_M4_T512_W1024_MR_I4H", 4, 302, None, -37, rng, "verify 4 rows shifted", False)
    run_qsa(c, rep, "q4_qsa_M8_T512_W1024_PF_I4H_LD640", "q4_qsa_M8_T512_W1024_MR_PF_I4H_LD640", 8, 301, None, -37, rng,
            "verify 8 rows shifted", False)
    run_qsa(c, rep, "q4_qsa_M16_T512_W1024_PF_I4H_LD640", "q4_qsa_M16_T512_W1024_MR_PF_I4H_LD640", 16, 301, None,
            -37, rng, "wide 16 rows shifted", False)
    # the chunk starts at 258 (258 % 4 = 2): rows [256, 258) are the previous chunk's - image tokens (rpos rows 0, 1) - and
    # the group [256, 260) completes in this chunk, so its key is roped at token 256's three positions
    p3 = image_positions(0, 200, 8, 8, 258 + 68)
    p3 = p3[256:]
    run_qsa(c, rep, "q4_qsa_M4096_T512_W256_PF_I4H", "q4_qsa_M4096_T512_W256_MR_PF_I4H", 68, 258, p3, 0, rng, "prompt pass 3D", True)
    run_qsa(c, rep, "q4_qsa_M2048_T512_W256_PF_I4H", "q4_qsa_M2048_T512_W256_MR_PF_I4H", 68, 258, p3, 0, rng,
            "prompt pass 3D (2048-row build)", True)
    print("FAILED: %d" % rep.failed if rep.failed else "mrope_pocl OK")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
