#!/usr/bin/env python3
"""A verify list's (or the plain step's) device time against its bytes, kernel group by kernel group.

Reads a profiled list's per-launch lines (tools/probe/qwen4_dflash_rounds ... --launches: "launch <M>-row <us> us
d<dev> <layer> <entry> <variant>") of one card or a tp card and prints, per group, the bytes its launches move on one
card, the floor, the measured ms, the floor as a share of the measured time and what the floor is; a group under 60 %
is marked. Host gaps are the list's wall less its launches' sum, their floor the launches x --launch-us (a list of as
many empty kernels replayed).

What a launch moves: every byte it must read or write once - its weights, tables, K and V and state, the rows it is
given and the rows it leaves, the partial sums a split linear or attention writes and the next launch reads. A byte a
launch reads again is not counted. The floor is of the launches as the engine makes them, by the memory they use:
  bytes     the card's memory at --gbs GB/s. A list's rows are small enough to be still in the cache when the next
            launch reads them, so a group of rows alone may pass 100 %
  link      what crosses to the other card: a crossing's fixed cost (--cross-us) and its bytes at --link-gbs GB/s
  host      tables read from host memory (the embedding and the n-gram rows of the qwen4_exp models) at --host-gbs
  launches  a launch whose bytes take less than an empty launch (--launch-us): only fewer launches make it faster

The byte counts come from the shapes in each variant's name and the model's widths (--model, MODELS below):
int4 weights K x N / 2 with an fp16 scale a 64-k group, int8 weights K x N with their scales, bf16 K x N x 2, the rows'
activations in and the outputs out (S partial sums a column where the linear is split along K). The routed experts a
layer read are --experts distinct experts (the default: the measured distinct routed experts of 8 consecutive prompt
rows, 32.8, and of two requests' 8-row lists, 61) plus the shared expert (another model: --experts, else rows x top-k as
an upper bound); a tp card reads each expert's half. Attention reads its selected positions' int8 K and V, each row its own list (--list positions, 2048); the rows of
one request share the cache's --depth positions, so together they read at most those.

The launch lines are the qwen4_exp engine's (Qwen4-35B-A3B, Qwen3.8-Flash-Next: qwen4_dflash_rounds --launches, or
b70-decode with B70_Q4_PROFILE=R); its kernel names place each launch in a group. Qwen3.8-27B's lists (probe_dflash_iter
--verify-profile or probe_tp_rows_step --profile, with --launches) read the same way: its MLP, GDN and attention
linears by shape and layer, the GDN state step, the full attention against --list positions of bf16 K and V, the
norms / residual / SiLU launches as their own group. A full head's launch that a gate skips (the candidate pass ran in
its place) moves nothing. Kernels whose names this file does not know are counted under "other" at their activations'
bytes. Inkling 2 Mini's per-stage sums (its "decode profile" and "row step profile" lines) are read with --model
inkling-2-mini.

usage: step_budget.py <profile.out> [--model qwen4-35b-a3b] [--device 0] [--wall ms] [--experts n] [--gbs 600] [--rows M]
                      [--requests N]   (several requests' row list, one per file: each request's own K, V and GDN state)

--prompt: the prompt pass instead, from b70-decode --bench --prefill-length 4096,32768 run with B70_PREFILL_PROFILE=2
(one card: the per-launch trace after each "pp:" line or before it; a qwen4_exp tp pair: the "tp prompt profile" table
of each card; Inkling 2 Mini, one card or tp: its "prompt profile" lines). Per kernel group it prints the FLOPs of the
launches the chunk walk makes (int ops on the int8 paths) against the card's matrix peak for the dtype they run (32
Xe-cores x 2048 bf16 FLOP a clock x --ghz, twice that for int8), their bytes against --gbs, and the floor: launch kind
by launch kind the larger of the two, summed over the group (the launches run one after the other). "bound by" names
what the floor is made of; beside compute and bytes:
  host     a table in host memory at --host-gbs (a prompt that repeats ids reads part of it from the cache)
  link     the rows a launch itself sends to the other card at --link-gbs
  cache    an attention that gathers each row's own positions: its loads at --cache-gbs, the rate such a gather reached
The work comes from the model's shapes (PROMPT below), the walk's forms and the prompt length: a linear reads its
weights once a chunk (int4, or the bf16 / int8 slab the pass keeps or makes: a slab made in the pass is its own launch,
int4 read and slab written) and its rows, and writes bf16, int8 or fp32 rows as its readers take them; an expert writes
a row for each of a token's top-k; the hyper-connections fold their source rows (one card's expert rows, top-k + 1 a
token; two cards' halves) into the four streams and write the normed row where a GEMM does not norm as it loads; the
GDN core's stages each read what the one before wrote, the state in and out once a call; the attention writes fp32
rows its gate reads. The int8 pass (--int8) runs the dense linears, the experts' and the attention's scores at the int8
rate where its kernels do. Host gaps are the wall less the kernels' sum, against launches x --launch-us. The profiled
run's wall carries its phase waits and events: pass the unprofiled run's rate (--tps 4096=10235,32768=9521, from a plain
--bench) for the wall. A profile of "-" prints only the whole floor against --tps.

usage: step_budget.py --prompt <bench.log> --model qwen4-35b-a3b [--tp] [--int8] [--tps N=t/s,...] [--ghz 2.8]

d1-Omni-2B (--model d1-omni-2b): b70-decode <d1> --bench --prefill-length 200,1024,4096,16384 with
B70_PREFILL_PROFILE=2 prints each length's launches by stage (one pass, one chunk); each linear shape is its own
group, the int8 pass's rotation + quantisation of the linears no norm or conv feeds another, the norms as fused
sandwiches.

--audio (with --prompt, d1-Omni-2B): the audio encoder instead, from b70-decode <d1> --bench --audio-seconds 10,60,600
with B70_PREFILL_PROFILE=2 (each length's encode trace before its "audio:" line; the passes' traces are read as
--prompt reads them). Per encoder group (AUDIO_STAGES) the work of a clip of n rows (T = 8 n frames): the downsampler's
3x3 stride-2 convolutions (one input channel to 256, then two depthwise; their maps written and read once, bf16), its
1x1 linears and lin_out (bf16 weights once, the maps in, fp32 sums out and read by the bias + SiLU epilogue, bf16
out), the 17 LFM2 layers' linears (weights once a clip, rows in, fp32 sums out; gate||up's SiLU epilogue writes its
bf16 half), the short conv, the attention prep, the window-32 attention, the residual folds and norms, and the
projector; the encode's wall is the unprofiled "encode ms" of the bench table, the host gaps its rest against
launches x --launch-us.

--draft: the DFlash drafter's lists instead, from qwen4_dflash_rounds --launches ("launch draft <list> <us> us <layer>
<entry> <variant>" and each list's "draft <list>: <ms> ms wall"): per list and kernel group its launches, bytes, floor
at --gbs and measured ms. The widths come from the variant names: gemm_sm LAYOUT 1 int4 g64 (K N / 2 + an f16 scale a
64-k group), LAYOUT 3 the 2-bit candidate head (288-byte tiles a 16 x 64 block), the rows in and fp32 out; the
candidates' top 64 reads the rows' logits; the rescore reads each candidate's int8 column in whole 256-byte
[16 k][16 n] tiles (K x 16 bytes a candidate); the attention each request's window of bf16 K and V (R positions;
a list named "N requests" reads N rings, else the variant's) and its partials, written by the part and read again by
the reduce; DSpine's bridge linears (gemv_bf16) their bf16 weights; a tp card's all-reduces (tp_send / tp_sum)
--cross-us a crossing plus its rows' fp32 sums at --link-gbs. Qwen3.8-27B's tp drafter: tp_dflash_test <model> <drafter> cost <depth> with B70_TP_LAUNCHES.

usage: step_budget.py --draft <rounds.out> [--gbs 600]

--recorded (--model muse-glimmer-1.5): a file of one pass's or one list's launches in their order, a line each
  launch <variant> <entry> <x>x<y>x<z groups> <us it adds> <us nothing ran before it>
a prompt pass, a decode or verify list, the drafter's list, one card's or a tp card's: what it is follows from the
variants. The rows, the chunks and their positions come from the grids; --depth is the context of a decode list,
--requests its requests, --at the position of a prompt chunk recorded alone. Compute, bytes and link as --prompt counts them; the time in which nothing ran on the card is
a row of its own, its floor the launches x --launch-us.

usage: step_budget.py --recorded <launches.txt> --model muse-glimmer-1.5 [--depth 4096] [--requests 1]
"""
import argparse
import re
import sys
from collections import defaultdict

# hidden, hyper-connection streams / low rank, expert width, top-k, head dim, the indexer's heads x dim, its top-B, the
# vocabulary, the int4 scale group
MODELS = {
    "qwen4-35b-a3b": dict(hidden=2048, hc=4, low=256, inter=512, top_k=8, head_dim=256, idx_heads=4, idx_dim=128,
                          topb=512, vocab=248320, group=64),
    "flash-next": dict(hidden=2560, hc=4, low=320, inter=640, top_k=10, head_dim=256, idx_heads=4, idx_dim=128,
                       topb=512, vocab=248320, group=128),
    "qwen3.8-27b": dict(hidden=5120, hc=1, low=0, inter=17408, top_k=0, head_dim=256, idx_heads=0, idx_dim=0, topb=0,
                        vocab=248320, group=128),
    "inkling-2-mini": dict(hidden=2304, hc=1, low=0, inter=0, top_k=0, head_dim=128, idx_heads=0, idx_dim=0, topb=0,
                           vocab=200064, group=32),
}
HIDDEN = HC = LOW = INTER = HEAD_DIM = IDX_DIM = IDX_HEADS = TOPB = VOCAB = GROUP = TOP_K = 0
SPLITS = {}   # a linear's columns -> the partial sums a column it writes (the _S<s> of the profile's gemm_sm launches)
REQUESTS = 0  # --requests: the requests a several-requests row list steps (0: one list's own count, from the names)
LIST = 2048   # the positions a QSA row attends (the 4k prompt: kernels::qwen4exp::kListMax's 2048 at most)
DEPTH = 4096  # the positions the indexer scores (the prompt's length)


def use_model(name):
    global HIDDEN, HC, LOW, INTER, HEAD_DIM, IDX_DIM, IDX_HEADS, TOPB, VOCAB, GROUP, TOP_K
    m = MODELS[name]
    HIDDEN, HC, LOW, INTER, HEAD_DIM = m["hidden"], m["hc"], m["low"], m["inter"], m["head_dim"]
    IDX_DIM, IDX_HEADS, TOPB, VOCAB, GROUP = m["idx_dim"], m["idx_heads"], m["topb"], m["vocab"], m["group"]
    TOP_K = m["top_k"]
    SPLITS.clear()
    return m


def i4(k, n):
    return k * n / 2 + k / GROUP * n * 2


def i3(k, n):   # int3 g64 (an _X3 binary's routed experts): 3 bits a weight and an fp16 scale a 64-k group
    return k * n * 3 / 8 + k / 64 * n * 2


def i8(k, n, group_scales=True):
    return k * n + (k / 32 * n * 2 if group_scales else n * 4)


def num(pattern, name, default=None):
    m = re.search(pattern, name)
    return int(m.group(1)) if m else default


def launch_bytes(entry, v, rows, tp, experts):
    """(group, bytes on the card) of one launch; rows: the list's rows (the variant's own M may be a request's)."""
    M = num(r"_M(\d+)", v, rows)
    hcn = HC * HIDDEN
    normed = hcn * 2 * 3 * M + hcn * 4   # a hyper-connection fold with its norm: H in and out, xn out, the norm's weights
    if entry.startswith("q4_hc_"):
        if entry == "q4_hc_down_i8":
            n = num(r"_N(\d+)", v)
            return "HC", i8(hcn, n) + M * hcn * 2 + M * n * 4
        if entry == "q4_hc_up_mix":
            return "HC", i8(LOW, hcn) + M * hcn * 2 + M * (LOW + 16) * 4 + M * HIDDEN * 2
        # combine + norm, by what it folds: a linear's fp32 partial sums, a bf16 row, the embedding (H not read), nothing
        src = num(r"_S(\d+)(?:_|$)", v, 0) * HIDDEN * 4 or (0 if re.search(r"_X(?:_|$)", v) else HIDDEN * 2)
        if re.search(r"_NN(?:_|$)", v):
            return "HC", M * (hcn * 2 * 2 + src)
        return "HC", normed + M * (src - (hcn * 2 if re.search(r"_[XE](?:_|$)", v) else 0))
    if entry.startswith(("q4_moe_", "q4_route", "q4_rot_")):
        inter, k = num(r"_I(\d+)", v, INTER), num(r"_T(\d+)_", v, TOP_K)
        x, h, part = M * HIDDEN * 2, M * (k + 1) * inter * 2, M * (k + 1) * HIDDEN * 4   # part: a row's expert sums, fp32
        tail = normed if "_HCT" in v else M * HIDDEN * 2   # y folded and normed in the same launch, or y
        if entry in ("q4_moe_gate_up", "q4_moe_down"):
            up = entry == "q4_moe_gate_up"
            per = i4(HIDDEN, 2 * inter) if up else i4(inter, HIDDEN)
            routed = per
            if "_X3" in v:   # an int3 layer: the routed experts int3, the shared one int4
                routed = i3(HIDDEN, 2 * inter) if up else i3(inter, HIDDEN)
            act = x * (2 if "_X3" in v else 1) + h if up else h + (part if tp or "_PL" in v else x)
            return "MoE (routed + shared)", experts * routed + per + act
        if entry.startswith("q4_rot_x"):   # an int3 layer's input rotations: the rows in and out
            return "MoE (routed + shared)", M * HIDDEN * 2 * 2
        if entry.startswith("q4_rot_"):    # its SwiGLU rows, the routed ones
            return "MoE (routed + shared)", M * k * inter * 2 * 2
        if entry == "q4_route":
            return "MoE (routed + shared)", M * (num(r"_N(\d+)", v, 0) * 4 + 128)
        if entry == "q4_moe_finish":
            return "MoE (routed + shared)", part + tail
        if entry == "q4_moe_finish_mail":
            return "tp exchange", part + tail
        return "MoE (routed + shared)", M * 1024   # the plan
    if entry in ("gemm_sm", "gemm_sm_wide", "gemv", "gemm_sm_i8w", "gemv_i8w", "gemv_bf16"):
        k, n = num(r"_K(\d+)", v), num(r"_N(\d+)", v)
        s = num(r"_S(\d+)_L", v, 1)
        if "_RG" in v:   # the row groups of a longer list in one launch
            M = rows
        if "_gate1" in v:
            return "head", 0.0
        if entry in ("gemm_sm_i8w", "gemv_i8w"):
            w = i8(k, n, group_scales=False)
        elif entry == "gemv_bf16":
            w = k * n * 2
        elif "_L3" in v:   # the 2-bit candidate head: 288-byte tiles a 16 x 64 block
            w = k * n * 288 / (16 * 64)
        else:
            w = i4(k, n)
        b = w + M * k * 2 + s * M * n * 4
        if n >= 100000 or "_gate2" in v:
            return "head", b
        if HC == 1 and INTER and (k in (INTER, INTER // 2) or n in (2 * INTER, INTER)):
            return "MLP linears", b   # Qwen3.8-27B: down (K the width or a tp card's half), gate||up
        if n == 5 * HIDDEN and HC > 1:
            return "PLE, taps", b
        if entry == "gemv_bf16" and n in (272, 528):
            return "MoE (routed + shared)", b   # the router + the shared expert's gate (256 / 512 experts + 16)
        return "linear", b   # placed by its layer below
    # the GDN heads: the variant's GK<k>V<v> (Qwen3.8-27B's builds name none on one card: its 16 / 48); a RUNS<r> build
    # steps r requests in one launch, each its own state and its M rows
    if entry in ("gdn_step", "gdn_rows_prep", "prep_gated_head"):
        gk, gv, runs = num(r"GK(\d+)", v, 16), num(r"V(\d+)", v, 48), num(r"_RUNS(\d+)", v, 1)
        qkv = ((2 * gk + gv) * 128 + 2 * gv) * 4   # a row's q, k, v and gates, fp32
        if entry == "prep_gated_head":   # z and the step's output in, bf16 out
            return "GDN core", M * gv * 128 * (4 + 4 + 2)
        if entry == "gdn_rows_prep":
            return "GDN core", rows * qkv * 2
        state, step = gv * 128 * 128 * 4 * 2, qkv + gv * 128 * 4
        if REQUESTS and ("_RUNS" in v or "_rows_" in v):   # the requests' states, not the list's room for them
            return "GDN core", REQUESTS * state + rows * step
        return "GDN core", runs * (state + M * step)
    # Qwen3.8-27B's full attention (24 / 4 heads one card, Q12KV2 on a tp card): the cores read the depth's bf16 K and V
    # (--list: the positions) and leave each key block's {max, sum, 256 dims} fp32 a q head and row for the reduce
    if entry.startswith(("attn_", "q4_qsa_")):
        q, kv = num(r"Q(\d+)", v, 24), num(r"KV(\d+)", v, 4)
        part = q * num(r"_T(\d+)", v, 8) * M * (HEAD_DIM + 2) * 4
        cols = 2 * (q + kv) * HEAD_DIM   # q, its gate, k and v
        core = "QSA core" if HC > 1 else "attention core"
        reqs = REQUESTS if REQUESTS and ("_ROWS" in v or "_RUNS" in v) else 1
        if entry in ("attn_decode_v2", "attn_verify_dpas"):
            if "_ROWS" in v:   # a row list reads each request's own K and V
                part, M = part * rows / M, rows
            return core, reqs * LIST * kv * HEAD_DIM * 2 * 2 + M * q * HEAD_DIM * 4 + part
        if entry == "attn_verify_slice_merge":   # a tp card's split walk: the partial and two slices in, the partial out
            return core, 4 * part
        if entry in ("attn_reduce_v2", "q4_qsa_reduce"):   # the partials and the gate in, bf16 out
            return core, part + M * q * HEAD_DIM * (4 + 2)
        if entry in ("attn_prep", "attn_prep_kv8"):   # the linear's partial sums in, q and the gate fp32 out, K and V
            return core, M * (SPLITS.get(cols, 1) * cols * 4 + 2 * q * HEAD_DIM * 4 +
                              2 * kv * HEAD_DIM * (1 if entry.endswith("kv8") else 2))
        if entry == "q4_qsa_attn":   # each row its own list of up to LIST positions: int8 K and V with their scales
            return core, reqs * min(M / reqs * LIST, DEPTH) * kv * (HEAD_DIM * 2 + 4) + M * LIST * 4 + \
                M * q * HEAD_DIM * 4 + part
        scores = M * DEPTH // 4 * 4   # a score a row and block of 4 positions
        if entry == "q4_qsa_score":   # each request's int4 index keys of the depth once (a block of 4 positions: the
            # nibbles and an fp32 scale a 64-dim group); a RUNS build scores every request of the list (runs of 4 rows)
            reqs = (REQUESTS or rows // 4) if "_RUNS" in v else 1
            return core, reqs * DEPTH // 4 * (IDX_DIM // 2 + IDX_DIM // 64 * 4) + scores
        if entry in ("q4_qsa_cand", "q4_qsa_select_cand", "q4_qsa_select"):
            return core, scores + (0 if entry == "q4_qsa_cand" else M * LIST * 4)
        return core, M * (IDX_HEADS + 1) * IDX_DIM * (4 + 1)   # the indexer's queries and keys: fp32 in, nibbles out
    if entry in ("tp_send", "tp_res_fold", "tp_sum"):
        wire = 2 if "_BF16" in v else 4
        if entry == "tp_send":   # the linear's partial sums in, their sum kept
            return "tp exchange", M * HIDDEN * 4 * (num(r"_S(\d+)", v, 1) + 1)
        if entry == "tp_res_fold":   # the card's sum and the peer's, the residual in and out
            return "tp exchange", M * HIDDEN * (4 + wire + 2 * 2)
        return "tp exchange", M * HIDDEN * (4 + wire) + (normed if "_HCT" in v else M * HIDDEN * 4)
    if entry == "prep_res_fold":   # a linear's partial sums, the residual in and out
        s = num(r"_SP(\d+)", v, 1)
        return "norms, residual, SiLU", M * HIDDEN * (s * 4 + (4 if s else 2))
    if entry == "prep_norm_finish":
        return "norms, residual, SiLU", M * HIDDEN * 2 * 2 + HIDDEN * 4
    if entry == "prep_silu_mul":   # gate||up's partial sums in, bf16 out
        inter = num(r"_I(\d+)", v, INTER)
        return "norms, residual, SiLU", M * inter * (SPLITS.get(2 * inter, 1) * 2 * 4 + 2)
    if entry == "df_candidate_select1":   # the candidate pass's rows of scores
        return "head", num(r"_R(\d+)", v, M) * num(r"_N(\d+)", v, VOCAB) * 4
    if entry == "head_cand_gather":   # the candidates' int8 columns, gathered into a small head
        return "head", num(r"_NC(\d+)", v, 0) * num(r"_K(\d+)", v) * 2
    if entry in ("head_cand_argmax", "df_candidate_stage2") or "argmax_stage2" in entry:
        return "head", M * 1024
    if "argmax" in entry:
        return "head", M * num(r"_N(\d+)", v, VOCAB) * 4
    if entry == "embed_gather":
        return ("host tables (embed, n-gram)", M * HIDDEN * 2) if HC > 1 else ("PLE, taps", M * HIDDEN * 2 * 2)
    if entry == "q4_ple_gather":   # e, bf16
        return "host tables (embed, n-gram)", M * HIDDEN * 2
    if entry == "q4_ple_block":   # key || value fp32, H in and out, the conv ring's row; the norms and the conv's taps
        return "PLE, taps", M * ((hcn + HIDDEN) * 4 + hcn * 2 * 3) + hcn * 4 * 7
    if entry == "q4_pf_ple_gate":   # the same block's first launch: H in, the gated and the normed rows out
        return "PLE, taps", M * ((hcn + HIDDEN) * 4 + hcn * 2 * 3) + hcn * 4 * 3
    if entry == "q4_pf_ple_conv":
        return "PLE, taps", M * hcn * 2 * 4 + hcn * 4 * 4
    if entry == "q4_pf_ple_ring":
        return "PLE, taps", M * hcn * 2 * 2
    if entry == "tap_mean":
        return "PLE, taps", M * HIDDEN * 2 * (num(r"_HC(\d+)", v, 1) + 1)
    return "other", M * HIDDEN * 2 * 4


def off_card(entry, v, rows):
    """(bytes over the cards' link, crossings, bytes from host memory) of one launch: what it sends."""
    M = num(r"_M(\d+)", v, rows)
    if v.endswith("_tp"):   # a linear that sends its rows' sums from its own launch
        return M * num(r"_N(\d+)", v) * 4, 1, 0
    if entry == "tp_sum" and re.search(r"_W\d+", v):   # the sum after such a linear only waits
        return 0, 0, 0
    if entry == "q4_moe_finish_mail":   # the routed and the shared experts' sums, fp32
        return M * 2 * HIDDEN * 4, 1, 0
    if entry in ("tp_send", "tp_sum"):
        return M * HIDDEN * (2 if "_BF16" in v else 4), 1, 0
    if entry.startswith("q4_rot_h") and "_TP" in v:   # the 64 columns of the block that lies across the cut
        return M * TOP_K * 64 * 4, 1, 0
    if entry == "embed_gather" and HC > 1:
        return 0, 0, M * HIDDEN * 2
    if entry == "q4_ple_gather":   # 16 int8 rows of hidden / 16 columns and their fp16 scales
        return 0, 0, M * (HIDDEN + 16 * 2)
    return 0, 0, 0


class Floor:
    """A group's floor in ms by what it is: each launch (or, for a prompt pass, each launch kind) at its slowest bound."""

    def __init__(self):
        self.by = defaultdict(float)

    def add(self, **ms):
        k = max(ms, key=lambda k: ms[k])
        self.by[k] += ms[k]

    def ms(self):
        return sum(self.by.values())

    def bound(self):
        """what makes up the floor, the largest first (at least a fifth of it)"""
        t = self.ms()
        return " + ".join(k for k, x in sorted(self.by.items(), key=lambda i: -i[1]) if x >= t / 5) if t else "-"


def ink_visits():
    """Inkling 2 Mini's 48 visits: (a full visit, its controllers run, the depth states its attention's mix reads, the
    states its experts' mix reads) - layers 0-23, layers 6-17 walked three times; a layer in six is a full one, a state is
    kept a block of six layers"""
    out, kept = [], 0
    walk = [(l, 0) for l in range(6)] + [(l, p) for p in range(3) for l in range(6, 18)] + [(l, 2) for l in range(18, 24)]
    for l, p in walk:
        if l == 6 and p:
            kept = 1
        attn = kept + 1
        kept += l % 6 == 0
        out.append((l % 6 == 5, 6 <= l < 18 and p > 0, attn, kept + 1))
    return out


def ink_bytes(what, rows, reqs, depth, t, cand, full_head):
    """(group, bytes on the card, bytes over the link) of one launch of a decode stage; the experts' weights come from
    the profile. t: 2 for a tp card (half of the heads and of every expert); cand: the 2-bit candidate head ran."""
    H, q, kv, dh, k, inter = 2304, 24 // t, 8 // t, 128, 8, 1152 // t
    F, B = rows * H * 4, rows * H * 2   # the list's rows of the hidden width, fp32 and bf16
    vis = ink_visits()
    mean = lambda x: sum(x) / len(x)
    stage, entry = what.rsplit(" ", 1) if " " in what else ("", what)
    if stage.startswith(("experts", "router")):
        g = "MoE (routed)"
        if entry.endswith("gate_up"):
            return g, B + rows * k * inter * 2, 0
        if entry.endswith("down"):   # a row's expert sums, fp32; the plain one-card step sums them and folds
            return g, rows * k * inter * 2 + (F * k if "union" in entry or t == 2 else F * 2), 0
        if entry.endswith("finish"):
            return g, F * k + (F if t == 2 else F * 2), 0
        if entry == "ink_post_conv":
            return g, F * 3, 0
        return g, (H * 128 * 2 + B if entry == "kol_route_logits" else 0) + rows * 128 * 4, 0
    if entry == "ink_post_conv":
        return "attention linears", F * 3 + H * 16, 0
    if stage == "qkv":   # q, its gate, k, v, the relative query and the sinks in one launch, int8
        n = (2 * 24 * dh + 2 * 8 * dh + 24 * 16) // t + 64
        return "attention linears", H * n + B + rows * n * 4, 0
    if stage == "o_proj":
        return "attention linears", q * dh * H + rows * q * dh * 2 + F, 0
    if stage.startswith("attention"):
        window = "window" in stage
        part = rows * q * (17 if window else 32) * (dh + 2) * 4   # {max, sum, 128 dims} a head and key block
        if entry == "ink_qkv_prep":
            return "attention core", rows * (q * (dh + 16) * 4 * 2 + 2 * kv * dh * (4 + 2)), 0
        if entry.endswith(("reduce", "merge")):
            return "attention core", part + rows * q * dh * (4 + 2), 0
        return "attention core", reqs * min(depth, 1024 if window else depth) * kv * dh * 2 * 2 + part + \
            rows * q * dh * 4, 0
    if entry == "tp_mail":
        return "tp exchange", F * 3, F
    if entry == "tp_mail_conv":   # the crossing with the output convolution after it: the sums stay in registers
        return "tp exchange", F * 5 + H * 16, F
    if stage == "head":
        g = "head"
        if entry == "gemm_sm":
            return g, H * 200064 * 288 / 1024 + B + rows * 200064 * 4, 0
        if entry == "gemm_sm_i8w":
            n = 512 if cand else full_head
            return g, H * n + B + rows * n * 4, 0
        if entry == "head_cand_gather":
            return g, 512 * H * 2, 0
        return g, rows * 200064 * 4 if entry in ("df_candidate_select1", "argmax_stage1") else 0, 0
    g = "glue (controllers, mixes, taps, norms)"
    qkv = 3 if stage == "controller qkv" else 1   # the attention's controllers are three streams, the experts' one
    if entry == "gemv_bf16":   # a controller's down (2 H -> 64) or its two gates (64 -> 2 x H): the mean of the two
        return g, qkv * (2 * H * 64 * 2 + rows * (2 * H * 2 + 64 * 4 + 64 * 2 + 2 * H * 4) / 2), 0
    if entry == "gemv_i8w":
        return g, H * 64 + B, 0
    if entry.endswith("mix_norm"):
        return g, F * mean([a for _, c, a, _ in vis if not c] + [m for _, c, _, m in vis if not c]) + B, 0
    if entry.endswith("mix_cat"):   # the states and the messages in; the mixed rows and the two normed halves out
        return g, F * (mean([a if qkv == 3 else m for _, c, a, m in vis if c]) + qkv * 2) + qkv * 2 * B, 0
    if entry.endswith("blend_norm"):   # the mixed rows, the messages and the gates in
        return g, qkv * (F * 4 + B), 0
    if entry == "ink_controller":   # a controller as one launch: the states and the messages in, the down's and the
        # two gates' weights, the normed rows out
        return g, F * (mean([a if qkv == 3 else m for _, c, a, m in vis if c]) + qkv) + qkv * (4 * H * 64 * 2 + B), 0
    return g, F * 2, 0


def inkling(a):
    """Inkling 2 Mini's b70-decode --profile (one card): its per-stage sums ("Inkling decode profile: <M>-row target
    ...", then "<ms> ms <n> launches  <stage> <entry>"), the experts' weights as the profile reports them."""
    lines = open(a.profile).read().splitlines()
    for i, l in enumerate(lines):
        m = re.match(r"Inkling (?:decode profile: |row step profile: (\d+) requests, )(\d+)-row target at (\d+), "
                     r"(\d+) launches, ([\d.]+) ms wall", l)
        if not m or int(m.group(2)) != (a.rows or 8) or int(m.group(1) or 0) != (a.requests or 0):
            continue
        reqs = int(m.group(1) or 1)
        rows, depth, nl, wall = int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5))
        us, by, n, floor = defaultdict(float), defaultdict(float), defaultdict(int), defaultdict(Floor)
        moe_mb, stages = 0.0, []
        # one request's step prints its experts after the profile, a several-requests one just before it
        for l2 in (lines[max(i - 2, 0):i] if a.requests else []) + lines[i + 1:]:
            e = re.match(r"(?:Inkling|  ) ?%d-row (?:step )?experts fp[48]: .* ([\d.]+) MB (?:of weights )?read" % rows, l2)
            if e:
                moe_mb += float(e.group(1))
                continue
            t = re.match(r"^\s+([\d.]+) ms\s+(\d+) launches\s+(?:[\d.]+ ms idle before\s+)?(.+)$", l2)
            if not t:
                if l2.startswith(("Inkling decode profile", "Inkling draft profile", "Inkling row step profile",
                                  "Inkling batched draft profile")):
                    break
                continue
            stages.append((float(t.group(1)), int(t.group(2)), t.group(3)))
        cand = any(what == "head gemm_sm" for _, _, what in stages)
        mem = 0.0
        for ms, cnt, what in stages:
            g, b, link = ink_bytes(what, rows, reqs, depth, 2 if a.tp else 1, cand, 200064 // (2 if a.tp else 1))
            if re.match(r"experts .*(gate_up|down)$", what):   # the profile's weights: two thirds the gate||up's
                kind = what.rsplit("_", 1)[-1]
                share = sum(c for _, c, w in stages if w.rsplit("_", 1)[-1] == kind and w.startswith("experts"))
                b += moe_mb * 1e6 / (2 if a.tp else 1) * (2 / 3 if what.endswith("up") else 1 / 3) / share
            t = dict(bytes=b / (a.gbs * 1e6), link=link / (a.link_gbs * 1e6) + (a.cross_us / 1000 if link else 0))
            mem += cnt * max(t.values())
            for _ in range(cnt):
                floor[g].add(launches=a.launch_us / 1000, **t)
            us[g] += ms * 1000
            by[g] += b * cnt
            n[g] += cnt
        total = sum(us.values()) / 1000
        print(f"{a.profile} (inkling-2-mini): {f'{reqs} requests, ' if a.requests else ''}{rows}-row target at depth {depth}, {'tp card' if a.tp else 'one card'}, floor at {a.gbs:g} GB/s "
              f"(attention: bf16 K and V of the window / the full depth)")
        print("| group | launches | MB | floor ms | measured ms | floor / measured | bound by |")
        print("|---|---|---|---|---|---|---|")
        for g in sorted(us, key=lambda g: -us[g]):
            fl = floor[g].ms()
            share = fl / (us[g] / 1000)
            mark = " **under 60 %**" if share < 0.6 else ""
            print(f"| {g} | {n[g]} | {by[g] / 1e6:.1f} | {fl:.3f} | {us[g] / 1000:.3f} | {share * 100:.0f} %{mark} | "
                  f"{floor[g].bound()} |")
        gap_floor = nl * a.launch_us / 1000
        gaps = wall - total
        print(f"| host gaps (wall - sum) | | | {gap_floor:.3f} | {gaps:.3f} | "
              f"{gap_floor / gaps * 100 if gaps > 0 else 100:.0f} % | launches |")
        print(f"| wall | {nl} | | {mem + gap_floor:.3f} | {wall:.3f} | {(mem + gap_floor) / wall * 100:.0f} % | |")
        return
    sys.exit("no Inkling decode profile of that row count")


# --prompt: each model's shapes (config.json). q4: a qwen4_exp model (GDN / QSA layers, top-k + shared experts, four
# hyper-connection streams); dense: Qwen3.8-27B (GDN / full attention, a dense MLP); ink: Inkling 2 Mini's 48 visits
# (40 window visits of 1,024 keys, 8 full), experts without a shared one.
PROMPT = {
    "qwen4-35b-a3b": dict(kind="q4", H=2048, layers=40, attn=10, gk=16, gv=32, dh=128, q=16, kv=2, hd=256, E=256, k=8,
                          I=512, hc=4, low=256, idxh=4, idxd=128, budget=2048, comp=4, vocab=248320),
    "flash-next": dict(kind="q4", H=2560, layers=48, attn=12, gk=16, gv=48, dh=128, q=24, kv=2, hd=256, E=512, k=10,
                       I=640, hc=4, low=320, idxh=4, idxd=128, budget=2048, comp=4, vocab=248320),
    "qwen3.8-27b": dict(kind="dense", H=5120, layers=64, attn=16, gk=16, gv=48, dh=128, q=24, kv=4, hd=256, inter=17408,
                        vocab=248320),
    "inkling-2-mini": dict(kind="ink", H=2304, layers=48, attn=8, q=24, kv=8, hd=128, window=1024, E=128, k=8, I=1152,
                           vocab=201024),
    "d1-omni-2b": dict(kind="lfm3", H=2048, layers=24, attn=11, conv=13, full=6, sliding=5, window=256, q=16, kv=4, hd=128,
                       qkvg=3088, inter=7680, vocab=128000, asked=52),
}
LFM3_LINEARS = {"conv_in": "conv in_proj (2048 -> 6144)", "qkvg": "q||k||v||gate (2048 -> 3088)",
                "conv_out": "out_proj + o_proj (2048 -> 2048)", "o_proj": "out_proj + o_proj (2048 -> 2048)",
                "w13": "gate||up (2048 -> 15360)", "w2": "down (7680 -> 2048)"}
LFM3_STAGES = {"conv": "short conv", "attn_prep": "attention prep", "flash_full": "attention core (full, set)",
               "flash_sliding": "attention core (sliding 256)", "sandwich": "norms + sandwich", "norm": "norms + sandwich",
               "head": "head", "embed": "PLE, embed"}
GROUPS = ["dense linears + HC GEMMs", "dense linears", *dict.fromkeys(LFM3_LINEARS.values()), "rotation + quantisation",
          "experts", "MoE glue", "GDN core", "short conv", "attention prep", "attention core",
          "attention core (full, set)", "attention core (sliding 256)", "QSA indexer + select", "HC combine + norm",
          "norms, residual, SiLU", "norms + sandwich", "tp sums", "glue (mixes, controllers, norms)", "n-gram block",
          "host tables (embed, n-gram)", "PLE, embed", "head", "other"]


def span(n, cap):
    """sum over a prompt's rows p = 0 .. n-1 of min(p + 1, cap): the positions each row attends"""
    if cap >= n:
        return n * (n + 1) / 2
    return cap * (cap + 1) / 2 + (n - cap) * cap


class Work:
    """A kernel group's work: its launch kinds, each {dtype: FLOPs} and its bytes by the memory they use (bytes: the card's;
    link, host, cache)"""

    def __init__(self):
        self.kinds = []

    def flops(self):
        out = defaultdict(float)
        for fs, _ in self.kinds:
            for d, f in fs.items():
                out[d] += f
        return dict(out)

    def bytes(self):
        return sum(b.get("bytes", 0.0) for _, b in self.kinds)

    def floor(self, a, peak):
        """(the group's Floor: launch kind by launch kind the slowest of its bounds; its FLOPs' ms; its card bytes' ms)"""
        rate = dict(bytes=a.gbs, link=a.link_gbs, host=a.host_gbs, cache=a.cache_gbs)
        fl = Floor()
        for fs, by in self.kinds:
            fl.add(compute=sum(f / peak[d] for d, f in fs.items()) * 1000,
                   **{k: b / (rate[k] * 1e6) for k, b in by.items()})
        return fl, sum(f / peak[d] for d, f in self.flops().items()) * 1000, self.bytes() / (a.gbs * 1e6)


def prompt_work(name, n, chunk, tp, int8, routed_bits=4, made=0.0, i8_sums=False):
    """group -> Work of an n-row prompt pass in chunks of `chunk` rows on one card (tp: a card's
    half of the heads, experts and linears' columns, and half of the rows of the gated residuals, the router, the
    controllers and the n-gram block, whose weights stay whole). made: the share of the linears' slabs the pass makes
    (the others were made at load); i8_sums: the two cards' halves cross as int8 rows"""
    m = PROMPT[name]
    t = 2 if tp else 1
    H, L, A = m["H"], m["layers"], m["attn"]
    chunks = -(-n // chunk)
    lin = "int8" if int8 else "bf16"
    w = {}

    def add(g, flops, dt, by, **off):
        w.setdefault(g, Work()).kinds.append(({dt: flops} if flops else {}, dict(bytes=by, **off)))

    # count K x N linears over `rows` rows: the weights once a chunk at `wb` bytes, a row's input and output bytes
    def linear(g, k, c, cnt, dt, wb, row, rows=n):
        add(g, rows * 2 * k * c * cnt, dt, chunks * k * c * cnt * wb + rows * cnt * row)

    # their slabs made in the pass: `src` bytes a weight read (0.53: int4 and its scales), the slab written
    def slabs(g, k, c, cnt, src, wb, share=1.0):
        if share:
            add(g, 0.0, "bf16", chunks * share * cnt * k * c * (src + wb))

    def pad(k):   # an int8 row: whole rotation blocks and its scale
        return -(-k // 1024) * 1024 + 4

    def gdn(g, layers, call):
        # a fused chunked delta rule (64-row sub-chunks): QK^T, A, the output's two terms and the state update. Bytes a
        # row and layer through its stages, each writing what the next reads (K = a q or k row, V = a v, z or o row,
        # bf16): front q k v in, conv'd out; the gates fp32; intra q k v and the gates in, w, u and the packed A2 (80 B a
        # head) out; scan q k w u A2 in, o out, the state in and out once a call of `call` rows; head z and o in, y out
        # (the int8 pass: out_proj's int8 row)
        gk, gv, dh = m["gk"] // t, m["gv"] // t, m["dh"]
        K, V = gk * dh * 2, gv * dh * 2
        r = n * layers
        add(g, 0.0, "bf16", r * (2 * (2 * K + V)))
        add(g, 0.0, "bf16", r * 16 * gv)
        add(g, r * gv * (2 * 64 * dh * 3), "bf16", r * (2 * K + 3 * V + 88 * gv))
        add(g, r * gv * 6 * dh * dh, "bf16", r * (2 * K + 3 * V + 84 * gv + 2 * gv * dh * dh * 4 / min(call, chunk)))
        add(g, 0.0, "bf16", r * (2 * V + (pad(V // 2) if int8 else V)))

    def prep(layers):   # the writer a row and layer: q, k and v's fp32 sums in; q out (int8 + its scale, or bf16), K and V
        # into the cache (int8 + an fp16 scale a head, or bf16)
        q, kv, hd = m["q"] // t, max(1, m["kv"] // t), m["hd"]
        out = q * (hd + 4) + 2 * kv * (hd + 2) if int8 else (q + 2 * kv) * hd * 2
        add("attention prep", 0.0, "bf16", n * layers * ((q + 2 * kv) * hd * 4 + out))

    # QK^T and PV over each row's positions; a row's q in and its fp32 output; K and V (kv_bytes a value of each) once a
    # chunk. pv: the passes of the P V product (2: P as two bf16 halves)
    def attention(g, layers, cap, kv_bytes, int8_scores, rows=n, pv=1):
        q, kv, hd = m["q"] // t, max(1, m["kv"] // t), m["hd"]
        f = 2 * q * hd * span(rows, cap) * layers
        ends = sum(min((c + 1) * chunk, rows) - (max(c * chunk - cap, 0) if cap < n else 0)
                   for c in range(-(-rows // chunk)))
        kind = ({"int8": f, "bf16": pv * f} if int8_scores else {"bf16": (1 + pv) * f},
                dict(bytes=layers * (ends * kv * hd * sum(kv_bytes) + rows * q * hd * (2 + 4))))
        w.setdefault(g, Work()).kinds.append(kind)

    def gate(layers):   # the output and the gate, fp32, in; the next linear's bf16 or int8 row out
        qn = m["q"] // t * m["hd"]
        add("attention core", 0.0, "bf16", n * layers * (qn * 8 + (pad(qn) if int8 else qn * 2)))

    if m["kind"] == "q4":
        G = L - A
        gk, gv, dh, q, kv, hd, hcn, low, E, k, I = (m["gk"], m["gv"], m["dh"], m["q"], m["kv"], m["hd"], m["hc"] * H,
                                                     m["low"], m["E"], m["k"], m["I"] // t)
        nr = n / t   # the rows of the gated residuals, the router and the n-gram block
        B, F = H * 2, H * 4   # a row of the hidden width, bf16 and fp32
        g = "dense linears + HC GEMMs"
        wb, x = (1, pad(H)) if int8 else (2, B)   # a kept slab's weight; a linear's input row
        for K, N, cnt, row in ((H, 2 * (gk + gv) * dh // t, G, x + 2 * (gk + gv) * dh // t * 2),   # bf16 out: the GDN core's
                               (gv * dh // t, H, G, (pad(gv * dh // t) if int8 else gv * dh // t * 2) + B),
                               (H, 2 * (q + kv) * hd // t, A, x + 2 * (q + kv) * hd // t * 4),     # fp32 out: the prep's
                               (q * hd // t, H, A, (pad(q * hd // t) if int8 else q * hd // t * 2) + B)):
            linear(g, K, N, cnt, lin, wb, row)
            slabs(g, K, N, cnt, 0.53, wb, made)
        if int8:   # the mixers' rows rotated and quantised from the hyper-connection's fp32 ones
            add(g, 0.0, "bf16", nr * L * (F + pad(H)))
        for K, N, cnt, rows, row in ((H, 128, G, nr if tp and int8 else n, B + 128 * 4),
                                     (H, m["idxh"] * m["idxd"] + m["idxd"], A, n, B + (m["idxh"] + 1) * m["idxd"] * 4),
                                     (H, 5 * H, 1, nr, B + 5 * F)):   # a||b, the indexer, the n-gram key||value
            linear(g, K, N, cnt, "bf16", 2, row, rows)
            slabs(g, K, N, cnt, 2, 2)
        # the hyper-connections: the down||inject GEMM over the normed row, then the up GEMM whose epilogue mixes the four
        # streams into x (the int8 pass: its fp32 row, and before the experts its int8 row too). The up's weights as two
        # bf16 halves, or int8 where the block's slabs are kept so
        made_hc, up8 = min(made, 1.0) if not int8 else float(name == "flash-next"), int8 and name != "flash-next"
        fin = hcn * 2 + B + (F + (H + H / 16) / 2 if int8 else 0)
        linear(g, hcn, low + 16, 2 * L, "bf16", 2, hcn * 2 + (low + 4) * 4, nr)
        if up8:
            linear(g, low, hcn, 2 * L, "int8", 1, low + 4 + fin, nr)
        else:
            linear(g, 2 * low, hcn, 2 * L, "bf16", 2, 4 * low + fin, nr)
        slabs(g, hcn, low + 16, 2 * L, 1.06, 2, made_hc)
        slabs(g, 2 * low, hcn, 2 * L, 0.53, 2, 0 if up8 else made_hc)
        # a token's top-k rows and the shared expert's: gate||up reads x in place (an int3 layer's bf16 pass: the gathered
        # rows) and writes the SwiGLU rows, the down writes a bf16 row of the hidden width for each
        x3 = routed_bits == 3
        we, ws = (3.25 / 8 if x3 else 0.53125), 0.53125
        g8 = 1 + 1 / 16   # an int8 value with its fp32 scale a 64 columns
        xin = H * g8 * (2 if x3 else 1) if int8 else (k + 1) * B if x3 else B
        h_out = (k * I * (4 if x3 else g8) if int8 else k * I * 2) + I * 2
        h_in = k * I * g8 if int8 else k * I * 2
        r = n * L
        add("experts", r * (k + 1) * 4 * H * I, lin, chunks * L * (E * we + ws) * 2 * H * I + r * (xin + h_out))
        own = tp and x3   # the shared expert's rows in the routed ones' down launch, else in one of their own
        add("experts", r * (k + own) * 2 * H * I, lin,
            chunks * L * (E * we + ws * own) * H * I + r * (h_in + own * I * 2 + (k + own) * B))
        if not own and (tp or int8):   # on two cards with the token's sum in its epilogue
            add("experts", r * 2 * H * I, "bf16", chunks * L * ws * H * I + r * (I * 2 + B + (k * B if tp else 0)))
        elif not own:
            add("experts", r * 2 * H * I, "bf16", r * (I * 2 + B))
        if x3:   # the rotations: x's rows, and the SwiGLU rows' with the block that lies across the cut
            add("experts", 0.0, "bf16", nr * L * (F + H * g8) if int8 else r * 2 * B)
            # two chunks or more on two cards: the block's words cross on the copy engine between two launches, each
            # over the rows (the words out in the first, in in the second)
            two = tp and chunks >= 2
            add("experts", 0.0, "bf16", (r * k * (I * (4 + g8 if int8 else 4) + 64 * 4)) * 2 if two else
                r * k * I * (4 + g8 if int8 else 4), link=r * k * 64 * 4 if tp and not two else 0)
        rg = "dense linears + HC GEMMs" if tp else "MoE glue"   # a tp table names kernels only: the router is a pf_gemm
        linear(rg, H, E + 16, L, "bf16", 2, B + (E + 16) * 4, nr)
        add("MoE glue", 0.0, "bf16", nr * L * ((E + 16) * 4 + 128) + r * 2 * (128 + k * 4))   # the route, the sort
        if x3 and not int8:
            add("MoE glue", 0.0, "bf16", r * (B + k * B))   # the routed rows gathered
        if own:
            add("MoE glue", 0.0, "bf16", r * ((k + 1) * B + B))   # a token's rows summed
        elif not tp:   # one card: the two layers whose sum the next fold does not take
            add("MoE glue", 0.0, "bf16", n * 2 * ((k + 1) * B + B))
        if i8_sums:   # a card's halves packed, then both added
            add("tp sums", 0.0, "bf16", 2 * r * (B + H * g8) + 2 * nr * L * (2 * H * g8 + B))
        gdn("GDN core", G, 256 if gv // t == 48 else 512 if gv // t == 32 else 1024 if gv // t == 16 else 16384)
        prep(A)
        dense = min(n, 2051)   # the rows that see at most the budget of positions: the flash, the others each its list
        attention("attention core", A, dense, (1, 1) if int8 else (2, 2), False, dense)
        sp, kvb = n - dense, 1 if int8 else 2
        if sp:
            qh, kvh = q // t, kv // t
            f = 2 * qh * hd * sp * m["budget"] * A
            ends = sum(min((c + 1) * chunk, n) for c in range(dense // chunk, chunks))
            w["attention core"].kinds.append((
                {"int8": f, "bf16": f} if int8 else {"bf16": 2 * f},
                dict(bytes=A * (ends * kvh * hd * 2 * kvb + sp * (qh * hd * 6 + m["budget"] * 4)),
                     cache=A * sp * m["budget"] * kvh * hd * 2 * kvb)))
        gate(A)
        # the indexer: its queries and keys quantised; a score a row and block of 4 positions written, then read by the
        # selection, whose lists the attention reads. Past 4,096 rows a chunk each card selects half of the rows and sends
        # the peer its blocks
        g = "QSA indexer + select"
        first, half = dense // chunk * chunk, 2 if tp and chunk > 4096 else 1
        scores = (span(n, n) - span(first, first)) / m["comp"] / half * 4
        idx = (m["idxh"] + 1) * m["idxd"]
        add(g, 0.0, "bf16", A * n * idx * 4.5)
        add(g, 0.0, "bf16", A * (scores + sum(min((c + 1) * chunk, n) for c in range(first // chunk, chunks)) / 4 * 72))
        add(g, 0.0, "bf16", A * (scores + (n - first) / half * m["budget"] * 4))
        if half == 2:
            add(g, 0.0, "bf16", A * n / 2 * (m["budget"] * 2 + m["budget"] * 5))
        # the hyper-connections' folds: H in and out and the block's rows - after a mixer its bf16 row, after the experts
        # one card's every row of the token, two cards' two halves (or their int8 sum) - and the normed row, but where the
        # GEMMs norm as they load (Qwen4-35B-A3B's bf16 slabs from 2,049 rows on); then the activations
        g = "HC combine + norm"
        xn = 0 if not int8 and name != "flash-next" and chunk / t > 2048 else hcn * 2
        after = (B if i8_sums else 2 * B) if tp else (k + 1) * B
        add(g, 0.0, "bf16", nr * L * (2 * hcn * 2 + xn + (after if tp else B)))
        add(g, 0.0, "bf16", nr * ((L - 2) * (2 * hcn * 2 + xn + after) + 2 * (2 * hcn * 2 + xn + B)))
        add(g, 0.0, "bf16", nr * 2 * L * low * (5 if up8 else 8))
        add("host tables (embed, n-gram)", 0.0, "bf16", nr * B, host=nr * B)
        add("host tables (embed, n-gram)", 0.0, "bf16", nr * B, host=nr * (H + 32))
        add("n-gram block", 0.0, "bf16", nr * (5 * F + hcn * 2 * 3))
        add("n-gram block", 0.0, "bf16", nr * hcn * 2 * 4)
        add("head", 2 * H * m["vocab"] / t, "bf16", H * m["vocab"] / t)
    elif m["kind"] == "dense":
        G = L - A
        gk, gv, dh, q, kv, hd, I = m["gk"], m["gv"], m["dh"], m["q"], m["kv"], m["hd"], m["inter"] // t
        B, F = H * 2, H * 4
        g = "dense linears"
        wb, x = (1, pad(H)) if int8 else (2, B)
        # a row-parallel linear's output: one card's fp32 row, or (int8) folded into the residual in its store; two
        # cards' bf16 half
        out = B if tp else 2 * B if int8 else F
        for K, N, cnt, row in ((H, 2 * (gk + gv) * dh // t, G, x + 2 * (gk + gv) * dh // t * 2),
                               (gv * dh // t, H, G, (pad(gv * dh // t) if int8 else gv * dh // t * 2) + out),
                               (H, 2 * (q + kv) * hd // t, A, x + 2 * (q + kv) * hd // t * 4),
                               (q * hd // t, H, A, (pad(q * hd // t) if int8 else q * hd // t * 2) + out),
                               (H, 2 * I, L, x + I * (4 if int8 else 2)),   # the SwiGLU's rows from the epilogue
                               (I, H, L, (pad(I) if int8 else I * 2) + out)):
            linear(g, K, N, cnt, lin, wb, row)
            slabs(g, K, N, cnt, 0.53, wb, made)
        if int8:   # the SwiGLU's fp32 rows rotated and quantised
            add(g, 0.0, "bf16", n * L * (I * 4 + pad(I)))
        linear(g, H, 128, G, "bf16", 2, B + 128 * 4)   # a||b
        gdn("GDN core", G, 1024 if tp else 256)
        prep(A)
        if int8:   # the cache's rows up to the chunk's end once a chunk: K copied, V widened to bf16
            ends = sum(min((c + 1) * chunk, n) for c in range(chunks))
            add("attention prep", 0.0, "bf16", A * ends * kv // t * hd * 5)
        attention("attention core", A, n, (1, 2) if int8 else (2, 2), int8)
        gate(A)
        # the residual's fold and the next norm: the linear's sum (two cards: both halves, its own launch) and the residual
        # in and out, the normed row out - bf16, or int8 with the bf16 row a GDN layer's a||b reads
        g = "norms, residual, SiLU"
        o = (pad(H) * 2 * L + B * G) / (2 * L) if int8 else B
        if tp:
            add(g, 0.0, "bf16", n * 2 * L * 4 * B)
        add(g, 0.0, "bf16", n * 2 * L * ((B if tp or int8 else F + 2 * B) + o))
        add("PLE, embed", 0.0, "bf16", n * B * 2)
        add("head", 2 * H * m["vocab"] / t, "int8", H * m["vocab"] / t)
    elif m["kind"] == "lfm3":
        # d1's one pass (n rows, one chunk): every linear's weights once, its rows in (int8 + a scale, or bf16) and its
        # output out (fp32 sums, the int8 pass's bf16 store of them; gate||up: the SiLU epilogue's bf16 half); the int8
        # pass's rotation + quantisation of the linears whose input no norm or conv writes (o_proj, down: bf16 in,
        # int8 over K rounded to 1024 out; the int8 pass's conv writes out_proj's int8 rows + scales); the norms as fused sandwiches (the partials, the residual in and out, the next linear's rows out); attention's
        # useful work (the full layers' `set` mask: about every row against every row; the sliding window of 256)
        C, F, S, q, kv, hd, I, N3 = m["conv"], m["full"], m["sliding"], m["q"], m["kv"], m["hd"], m["inter"], m["qkvg"]
        wb, xb, pb = (1, 1, 2) if int8 else (2, 2, 4)
        for g, k, c, cnt, silu in ((LFM3_LINEARS["conv_in"], H, 3 * H, C, False),
                                   (LFM3_LINEARS["qkvg"], H, N3, F + S, False),
                                   (LFM3_LINEARS["o_proj"], q * hd, H, L, False),
                                   (LFM3_LINEARS["w13"], H, 2 * I, L, True),
                                   (LFM3_LINEARS["w2"], I, H, L, False)):
            add(g, 2 * n * k * c * cnt, lin, cnt * (k * c * wb + (c * 4 if int8 else 0) + n * k * xb +
                                                    n * (c if silu else c * pb)))
        if int8:
            add("rotation + quantisation", 0.0, "bf16", (F + S) * n * (H * 2 + H + 4) + L * n * (I * 2 + 8192 + 4))
        add("norms + sandwich", 0.0, "bf16", n * H * (2 + xb) + 2 * L * n * H * (pb + 4 + xb) + n * H * (2 - xb))
        add("short conv", 0.0, "bf16", C * n * (3 * H * pb + (H + 4 if int8 else H * 2)))
        add("attention prep", 0.0, "bf16", (F + S) * n * (3328 * pb + q * hd * 2 + 2 * kv * hd * 2 + q * 4))   # q bf16
        per_row = n * (2 * kv * hd * 2 + q * hd * 2 + q * hd * 2)
        add("attention core (full, set)", 4 * q * hd * n * n * F, "bf16", F * per_row)
        add("attention core (sliding 256)", 4 * q * hd * span(n, m["window"]) * S, "bf16", S * per_row)
        add("PLE, embed", 0.0, "bf16", n * H * 2 * 2)
        # the head at the bench's asked ids (cli/d1.h kAsked): their embedding rows gathered (read and written), read
        # by the GEMM, the slot's row in, fp32 logits out
        add("head", 2 * H * m["asked"], "bf16", m["asked"] * H * 2 * 3 + H * 2 + m["asked"] * 4)
    else:
        q, kv, hd, E, k, I = m["q"] // t, m["kv"] // t, m["hd"], m["E"], m["k"], m["I"] // t
        nr = n / t   # the rows of the norms, mixes, controllers and the router: a card's half
        B, F, vis = H * 2, H * 4, ink_visits()
        C = sum(c for _, c, _, _ in vis)   # the visits with controllers
        g = "dense linears"
        wb, x = (1, H + 4) if int8 else (2, B)
        # q, its gate, the relative query, k, v; then o from the attention's rows. fp32 out
        for K, N, cnt in ((H, q * hd, 2 * L), (H, q * 16, L), (H, kv * hd, 2 * L), (q * hd, H, L)):
            linear(g, K, N, cnt, lin, wb, (x if K == H else q * hd * (1 if int8 else 2)) + N * 4)
            slabs(g, K, N, cnt, 2, 2, 0 if int8 else 1)
        if int8:   # o's rows rotated and quantised (one card: fp32 rows; two: bf16 ones, and the glue's rows here too)
            add(g, 0.0, "bf16", n * L * q * hd * (3 if tp else 5))
            if tp:
                add(g, 0.0, "bf16", nr * sum(3 if c or f else 1 for f, c, _, _ in vis) * (B + H))
        # the bf16 ones: the sinks and a full visit's taps (64 columns), the controllers' downs, the router
        for K, N, cnt, rows in ((H, 64, L + 2 * A, n), (2 * H, 64, 4 * C, nr), (H, E, L, nr)):
            linear(g, K, N, cnt, "bf16", 2, K * 2 + N * 4, rows)
            slabs(g, K, N, cnt, 2, 2)
        # a token's top-k rows: gathered, gate||up, the SwiGLU a launch of its own, down. Two cards' int8 pass: gate||up of
        # the fp4 visits in int8 on x's rows in place, the SwiGLU in its epilogue
        we, r = 0.602, n * L
        i8 = 44 / 48 if int8 and tp else 0.0   # the visits (all but the four fp8 ones) with that form
        gu = r * k * 4 * H * I
        add("experts", gu * (1 - i8), "bf16", (1 - i8) * (chunks * L * E * we * 2 * H * I + r * k * (B + 2 * I * 2)))
        add("experts", 0.0, "bf16", (1 - i8) * r * k * I * (4 + 2))
        if i8:
            add("experts", gu * i8, "int8", i8 * (chunks * L * E * 0.53125 * 2 * H * I + r * (H + H / 16 + k * I * 2)))
        add("experts", gu / 2, "bf16", chunks * L * E * we * H * I + r * k * (I * 2 + B))
        add("MoE glue", 0.0, "bf16", nr * L * (E * 4 + 128) + r * 2 * (128 + k * 4))   # the route, the sort
        add("MoE glue", 0.0, "bf16", (1 - i8) * r * (B + k * B))                       # the gather
        add("MoE glue", 0.0, "bf16", r * (k * B + (F if tp else 2 * F)))              # the token's sum (one card: folded)
        # the prep a row and visit: q and relative read and written (fp32), k and v's projections in (fp32), K and V
        # into the cache (the window visits bf16, the full ones int8 + an fp16 scale a head on the int8 pass)
        full = 2 * kv * (hd + 2) if int8 else 2 * kv * hd * 2
        add("attention prep", 0.0, "bf16",
            n * (L * (q * hd * 8 + q * 16 * 8 + 2 * kv * hd * 4) + (L - A) * 2 * kv * hd * 2 + A * full))
        attention("attention core", L - A, m["window"], (2, 2), False, pv=2)
        attention("attention core", A, n, (1, 1) if int8 else (2, 2), int8, pv=2)
        add("attention core", 0.0, "bf16", r * q * hd * 4)   # the gate, in the same launch
        # the glue a row: the depth states an attention's or the experts' mix reads (fp32), the attention's sum folded into
        # the residual (its row, the residual in and out), the normed rows out (bf16; one card's int8 pass: int8 beside)
        g = "glue (mixes, controllers, norms)"
        o = B + H + 4 if int8 and not tp else B
        mx = B if not int8 or tp else F   # a mixed row between a controller's two launches
        plain = [v for v in vis if not v[1]]
        ctl = [v for v in vis if v[1]]
        add(g, 0.0, "bf16", nr * sum(a_ * F + (3 if f else 1) * o for f, _, a_, _ in plain))
        add(g, 0.0, "bf16", nr * sum(3 * F + (e - 1) * F + B for _, _, _, e in plain))
        add(g, 0.0, "bf16", nr * C * (2 * F + 4 * B))                                        # the four messages
        add(g, 0.0, "bf16", nr * sum(a_ * F + 3 * (B + mx + 2 * B) for _, _, a_, _ in ctl))   # mix and the two halves
        add(g, 0.0, "bf16", nr * C * 3 * (2 * mx + B + o))                                    # the gates and the norm
        add(g, 0.0, "bf16", nr * sum(3 * F + (e - 1) * F + B + B + 2 * B for _, _, _, e in ctl))
        add(g, 0.0, "bf16", nr * C * (2 * B + B + B))
        if tp:   # a card's sums packed, both added, then the experts' folded
            half = H + H / 16 if i8_sums else B
            add(g, 0.0, "bf16", 2 * r * (F + half) + 2 * nr * L * (2 * half + F) + nr * L * 3 * F)
        add("PLE, embed", 0.0, "bf16", n * (B + F))
        add("head", 2 * H * m["vocab"], "bf16", H * m["vocab"])
    return w


def prompt_group(model, stage, entry):
    kind = PROMPT[model]["kind"]
    if kind == "lfm3":
        if entry == "pf_quant_had":
            return "rotation + quantisation"
        return LFM3_LINEARS.get(stage) or LFM3_STAGES.get(stage, "other")
    if kind == "ink":
        if stage.startswith(("fp4", "fp8")):
            return "experts"
        if stage.startswith("linear") or entry in ("pf_gemm", "pf_gemm_i8", "pf_gemm_small", "ink_quant_rot") or \
                entry.startswith("pf_ink_"):
            return "dense linears"
        if entry == "ink_qkv_prep":
            return "attention prep"
        if stage in ("window", "full") or entry.startswith("kol_pf_flash"):
            return "attention core"
        if entry in ("kol_route", "kol_pf_gather", "pf_moe_hist", "pf_moe_scan", "pf_moe_scatter", "pf_moe_gather_i8g",
                     "ink_prefill_moe_combine") or entry.startswith("pf_moe_"):
            return "MoE glue" if not entry.startswith(("pf_moe_q4gemm", "pf_moe_w4a8", "pf_moe_i8_gu")) else "experts"
        if "argmax" in entry or entry == "gemm_sm_i8w":
            return "head"
        if entry.startswith("ink_embed"):
            return "PLE, embed"
        return "glue (mixes, controllers, norms)"
    if "argmax" in entry or stage == "head" or entry in ("gemv_i8w", "gemv_bf16", "q4_hc_down_i8", "q4_hc_up_mix"):
        return "head"
    if entry.startswith(("pf_moe_q4gemm", "pf_moe_w4a8", "pf_moe_i8_gu", "pf_moe_i8_dn", "q4_rot_")):   # q4_rot_: int3 layers
        return "experts"
    if stage in ("moe_route", "moe_sort", "moe_gather", "moe_combine") or entry.startswith(
            ("q4_route", "pf_moe_", "q4_pf_gather_routed", "q4_pf_moe_combine", "pf_quant_g64")):
        return "MoE glue"
    if entry.startswith(("pf_gdn", "pf_gated_head")) or stage.startswith("gdn_") and entry != "pf_gemm":
        return "GDN core"
    if entry.startswith("q4_qsa_"):
        return "QSA indexer + select"
    if entry.startswith("pf_tp_sum") or entry.startswith("pf_tp_pack") or stage == "" and entry == "pf_moe_i8_quant":
        return "tp sums"
    if entry in ("attn_prep_kv8", "pf_attn_prep", "kv8_widen"):
        return "attention prep"
    if entry.startswith(("pf_flash_attn", "q4_pf_sparse_attn", "pf_attn", "attn_prep", "pf_softmax")):
        return "attention core"
    if entry.startswith(("q4_hc_combine_norm", "q4_hc_up_act", "q4_hc_up_fin")):
        return "HC combine + norm"
    if entry.startswith(("pf_embed_gather", "q4_pf_ple", "q4_ple")):
        if kind != "q4":
            return "PLE, embed"
        return "n-gram block" if entry.startswith("q4_pf") else "host tables (embed, n-gram)"
    if entry.startswith(("pf_res_fold", "pf_tp_res_fold", "pf_res_norm", "pf_norm_finish", "pf_silu", "pf_rms")):
        return "norms, residual, SiLU"
    if entry.startswith(("pf_gemm", "pf_dequant", "pf_int4_slab", "kol_pf_bf16_slab", "q4_hc_slab_i8",
                         "q4_hc_up_slab_i8", "pf_quant_had", "pf_requant_rot", "pf_route_slab")):
        return "dense linears + HC GEMMs" if kind == "q4" else "dense linears"
    return "other"


def prompt_blocks(path):
    """[{ids, wall, launches, chunk, cards: [{(stage, entry): [launches, ms]}]}], one a timed prompt pass (the last of
    each length: a bench's untimed warm-up pass of the first length comes first)"""
    lines = open(path).read().splitlines()
    out, traces, pps = {}, [], []
    chunk = 4096
    i = 0
    while i < len(lines):
        l = lines[i]
        m = re.search(r"chunk (\d+)", l)
        if m and (l.startswith("prefill") or l.startswith("pp:")):
            chunk = int(m.group(1))
        m = re.match(r"^pp: (\d+) ids in ([\d.]+) ms .*?(\d+) L0\s+launches", l)
        if m:
            pps.append((int(m.group(1)), float(m.group(2)), int(m.group(3)), chunk))
        if l.startswith("  per-launch trace"):
            each = {}
            i += 1
            while i < len(lines):
                t = re.match(r"^\s{4}(\S+)\s+(\S+)\s+(\d+)\s+([\d.]+)$", lines[i])
                if not t:
                    break
                each[(t.group(1), t.group(2))] = [int(t.group(3)), float(t.group(4))]
                i += 1
            if not (i < len(lines) and lines[i].startswith("audio: ")):   # an encode's trace is audio_blocks'
                traces.append(each)
            continue
        m = re.match(r"^tp prompt profile: (\d+) ids in ([\d.]+) ms; card 0 kernels [\d.]+ ms in (\d+) launches", l)
        if m:
            cards = [{}, {}]
            i += 1
            while i < len(lines):
                t = re.match(r"^\s+([\d.]+)\s+[\d.]+ %\s+(\d+)\s+[\d.]+ ms \|\s+([\d.]+)\s+[\d.]+ %\s+(\d+)\s+[\d.]+ ms \| (\S+)",
                             lines[i])
                if not t:
                    if lines[i].lstrip().startswith("card 0 ms"):
                        i += 1
                        continue
                    break
                cards[0][("", t.group(5))] = [int(t.group(2)), float(t.group(1))]
                cards[1][("", t.group(5))] = [int(t.group(4)), float(t.group(3))]
                i += 1
            out[int(m.group(1))] = dict(ids=int(m.group(1)), wall=float(m.group(2)), launches=int(m.group(3)),
                                        chunk=chunk, cards=cards)
            continue
        m = re.match(r"^Inkling (?:tp card (\d) )?prompt profile: (\d+) ids, (\d+) launches, ([\d.]+) ms wall", l)
        if m:
            each = {}
            i += 1
            while i < len(lines):
                t = re.match(r"^\s+([\d.]+) ms\s+(\d+) launches\s+(?:[\d.]+ ms idle before\s+)?(.+)$", lines[i])
                if not t:
                    break
                parts = t.group(3).rsplit(" ", 1)
                key = (parts[0], parts[1]) if len(parts) == 2 else ("", parts[0])
                e = each.setdefault(key, [0, 0.0])
                e[0] += int(t.group(2))
                e[1] += float(t.group(1))
                i += 1
            ids, card = int(m.group(2)), int(m.group(1) or 0)
            b = out.get(ids)
            if b is None or card == 0:
                b = out[ids] = dict(ids=ids, wall=float(m.group(4)), launches=int(m.group(3)), chunk=chunk, cards=[])
            b["cards"].append(each)
            continue
        i += 1
    for ids, _, _, ch in pps:   # a profile block comes before its pass's pp line, which names the chunk rows it walked
        if ids in out:
            out[ids]["chunk"] = ch
    for each, (ids, wall, nl, ch) in zip(traces[len(traces) - len(pps):], pps):   # a warm-up's trace has no pp line
        out[ids] = dict(ids=ids, wall=wall, launches=nl, chunk=ch, cards=[each])
    return [out[k] for k in sorted(out)]


AUDIO_STAGES = {"ds_conv": "downsampler convs (3x3 s2)", "ds_lin": "downsampler 1x1 + lin_out",
                "conv_in": "conv in_proj (768 -> 2304)", "qkv": "q||k||v (768 -> 1536)",
                "conv_out": "out_proj + o_proj (768 -> 768)", "o_proj": "out_proj + o_proj (768 -> 768)",
                "w13": "gate||up (768 -> 3584)", "w2": "down (1792 -> 768)", "conv": "short conv (3 taps)",
                "attn_prep": "attention prep", "flash": "attention core (window 32)", "fold": "residual + norms",
                "proj": "projector (LayerNorm, 768 -> 2048 -> 2048)"}


def audio_work(n):
    """group -> ({"bf16": FLOPs}, bytes) of one encode of an n-row clip (8 n frames; spec of the encoder: 128 mel bins,
    256 channels, 17 LFM2 layers of 768 - 10 conv, 7 attention, 8 / 4 heads of 96, window 32 - gate||up 2 x 1792, the
    projector 768 -> 2048 -> 2048)"""
    H, C, M, L, LC, LA, I, P = 768, 256, 128, 17, 10, 7, 1792, 2048
    T, t1, t2 = 8 * n, 4 * n, 2 * n
    w = {}

    def add(g, flops, by):
        f, b = w.setdefault(AUDIO_STAGES[g], ({}, 0.0))
        f["bf16"] = f.get("bf16", 0.0) + flops
        w[AUDIO_STAGES[g]] = (f, b + by)

    # conv_in: the mel map in, its 64 x 256 map out; conv_mid and conv_end: each map in, the next out (bf16)
    add("ds_conv", 2 * 9 * C * (64 * t1 + 32 * t2 + 16 * n),
        T * M * 2 + 64 * C * t1 * 2 + (64 * C * t1 + 32 * C * t2) * 2 + (32 * C * t2 + 16 * C * n) * 2)
    for k, nout, rows in ((C, C, 32 * t2), (C, C, 16 * n), (16 * C, H, n)):   # lin_mid, lin_end, lin_out
        add("ds_lin", 2 * rows * k * nout, k * nout * 2 + rows * (k * 2 + nout * 4) + rows * nout * (4 + 2))
    for g, k, c, cnt, silu in (("conv_in", H, 3 * H, LC, False), ("qkv", H, 2 * H, LA, False),
                               ("conv_out", H, H, LC, False), ("o_proj", H, H, LA, False),
                               ("w13", H, 2 * I, L, True), ("w2", I, H, L, False)):
        add(g, 2 * n * k * c * cnt, cnt * (k * c * 2 + n * k * 2 + n * (c if silu else c * 4)))
    add("conv", 0.0, LC * n * (3 * H * 4 + H * 2))
    add("attn_prep", 0.0, LA * n * (2 * H * 4 + H * 2 + 2 * (H // 2) * 2))
    add("flash", 4 * 8 * 96 * span(n, 32) * LA, LA * n * (H * 2 + 2 * (H // 2) * 2 + H * 2))
    add("fold", 0.0, 2 * L * n * H * (4 + 2 + 2 + 2 + 2))   # partial in, residual in and out, the norm's in and out
    add("proj", 2 * n * (H * P + P * P),
        n * H * 4 + (H * P + P * P) * 2 + n * (H * 2 + P * 4 + P * 4 + P * 2 + P * 2 + P * 4 + P * 4 + P * 2))
    return w


def audio_blocks(path):
    """[{seconds, rows, wall (the unprofiled encode ms), launches, trace}], one an encoded clip length"""
    lines = open(path).read().splitlines()
    walls, out, i = {}, [], 0
    while i < len(lines):
        t = re.match(r"^\| (\d+) \| (\d+) \| [\d.]+ \| ([\d.]+) \|", lines[i])
        if t:
            walls[int(t.group(1))] = float(t.group(3))
        if lines[i].startswith("  per-launch trace"):
            each = {}
            i += 1
            while i < len(lines):
                t = re.match(r"^\s{4}(\S+)\s+(\S+)\s+(\d+)\s+([\d.]+)$", lines[i])
                if not t:
                    break
                each[(t.group(1), t.group(2))] = [int(t.group(3)), float(t.group(4))]
                i += 1
            m = re.match(r"^audio: (\d+) s, (\d+) rows in ([\d.]+) ms .*?(\d+) L0 launches", lines[i]) \
                if i < len(lines) else None
            if m:
                s_ = int(m.group(1))
                out.append(dict(seconds=s_, rows=int(m.group(2)), wall=walls.get(s_, float(m.group(3))),
                                profiled=s_ not in walls, launches=int(m.group(4)), trace=each))
            continue
        i += 1
    return out


def audio(a):
    peak = 32 * 2048 * a.ghz * 1e9
    for blk in audio_blocks(a.profile):
        n, wall = blk["rows"], blk["wall"]
        w = audio_work(n)
        us, cnt = defaultdict(float), defaultdict(int)
        for (stage, entry), (nl, ms) in blk["trace"].items():
            g = AUDIO_STAGES.get(stage, "other")
            us[g] += ms
            cnt[g] += nl
        total = sum(us.values())
        print(f"\n{a.profile} (d1-Omni-2B audio encoder, one card, bf16): a {blk['seconds']} s clip, {n} rows, encode "
              f"wall {wall:.2f} ms ({'PROFILED' if blk['profiled'] else 'unprofiled'}); peaks bf16 {peak / 1e12:.1f} "
              f"TFLOP/s, {a.gbs:g} GB/s")
        print("| group | launches | GFLOP (dtype) | GB | compute floor ms | byte floor ms | floor ms | measured ms "
              "| % of floor | share of wall |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        fl_sum = 0.0
        for g in list(dict.fromkeys(AUDIO_STAGES.values())) + sorted(set(us) - set(AUDIO_STAGES.values())):
            if g not in us and g not in w:
                continue
            fs, by = w.get(g, ({}, 0.0))
            cf = sum(fs.values()) / peak * 1000
            bf = by / (a.gbs * 1e6)
            floor = max(cf, bf)
            fl_sum += floor
            ms = us.get(g, 0.0)
            gf = f"{sum(fs.values()) / 1e9:,.2f} bf16" if sum(fs.values()) else "-"
            share = f"{floor / ms * 100:.0f} %" if ms else "-"
            mark = " **under 30 %**" if ms and floor / ms < 0.3 else ""
            print(f"| {g} | {cnt.get(g, 0)} | {gf} | {by / 1e9:.3f} | {cf:.3f} | {bf:.3f} | {floor:.3f} | {ms:.3f} "
                  f"| {share}{mark} | {ms / wall * 100:.1f} % |")
        nl = sum(cnt.values())
        gap_floor, gaps = nl * a.launch_us / 1000, wall - total
        print(f"| kernels (sum) | {nl} | | | | | {fl_sum:.3f} | {total:.3f} | {fl_sum / total * 100:.0f} % | "
              f"{total / wall * 100:.1f} % |")
        print(f"| launches, host gaps (wall - sum) | {nl} | | | | | {gap_floor:.3f} | {gaps:.3f} | "
              f"{gap_floor / gaps * 100 if gaps > 0 else 100:.0f} % | {gaps / wall * 100:.1f} % |")
        print(f"| wall | | | | | | {fl_sum + gap_floor:.3f} | {wall:.3f} | {(fl_sum + gap_floor) / wall * 100:.0f} % "
              f"| {blk['seconds'] / (fl_sum + gap_floor) * 1000:,.0f} s of audio a second at the floor |")


def slabs_made(path, each, model, tp, int8):
    """the share of the linears' slabs the pass makes chunk by chunk: none where no launch makes them, else what the
    bytes kept at load (the profile's "resident ... slabs" line) leave"""
    if not any(e.startswith(("pf_dequant_slab", "pf_int4_slab", "pf_requant_rot")) for _, e in each):
        return 0.0
    kept = re.search(r"(?m)^prefill: resident (?:bf16|int8) \w+ slabs ([\d.]+)", open(path).read())
    m = PROMPT[model]
    if not kept or m["kind"] != "dense":
        return 1.0
    H, A, G = m["H"], m["attn"], m["layers"] - m["attn"]
    weights = H * (G * (2 * (m["gk"] + m["gv"]) + m["gv"]) * m["dh"] + A * (3 * m["q"] + 2 * m["kv"]) * m["hd"] +
                   3 * m["layers"] * m["inter"])
    return max(0.0, 1 - float(kept.group(1)) * 1e9 * (2 if tp else 1) / (weights * (1 if int8 else 2)))


def prompt(a):
    peak = {"bf16": 32 * 2048 * a.ghz * 1e9, "int8": 2 * 32 * 2048 * a.ghz * 1e9}
    tps = {int(k): float(v) for k, v in (x.split("=") for x in a.tps.split(","))} if a.tps else {}
    mode = f"{'tp card' if a.tp else 'one card'}, {'l0-int8' if a.int8 else 'l0 (bf16)'}"
    if a.profile == "-":
        for n, r in sorted(tps.items()):
            w = prompt_work(a.model, n, a.chunk, a.tp, a.int8, a.routed_bits)
            fl = sum(x.floor(a, peak)[0].ms() for x in w.values())
            wall = n / r * 1000
            print(f"{a.model} {mode}, {n} ids: floor {fl:.1f} ms ({n / fl * 1000:,.0f} t/s) against {wall:.1f} ms "
                  f"({r:,.0f} t/s): {fl / wall * 100:.0f} % (no profile: the groups are not split)")
        return
    for blk in prompt_blocks(a.profile):
        n, chunk = blk["ids"], blk["chunk"]
        wall = n / tps[n] * 1000 if n in tps else blk["wall"]
        for ci, each in enumerate(blk["cards"]):
            if ci != a.device_n:
                continue
            w = prompt_work(a.model, n, chunk, a.tp, a.int8, a.routed_bits,
                            slabs_made(a.profile, each, a.model, a.tp, a.int8),
                            any(e.startswith("pf_tp_sum_i8") for _, e in each))
            us, cnt = defaultdict(float), defaultdict(int)
            for (stage, entry), (nl, ms) in each.items():
                g = prompt_group(a.model, stage, entry)
                us[g] += ms
                cnt[g] += nl
            total = sum(us.values())
            print(f"\n{a.profile} ({a.model}, {mode}{', card ' + str(ci) if a.tp else ''}): {n} ids in {chunk}-row "
                  f"chunks, wall {wall:.1f} ms ({n / wall * 1000:,.0f} t/s{', unprofiled' if n in tps else ', PROFILED'}); "
                  f"peaks bf16 {peak['bf16'] / 1e12:.1f} TFLOP/s, int8 {peak['int8'] / 1e12:.1f} TOP/s, {a.gbs:g} GB/s")
            print("| group | launches | GFLOP (dtype) | GB | compute floor ms | byte floor ms | floor ms | measured ms "
                  "| % of floor | share of wall | bound by |")
            print("|---|---|---|---|---|---|---|---|---|---|---|")
            fl_sum = 0.0
            for g in GROUPS + sorted(set(us) - set(GROUPS)):
                if g not in us and g not in w:
                    continue
                work = w.get(g, Work())
                fl, cf, bf = work.floor(a, peak)
                floor = fl.ms()
                fl_sum += floor
                ms = us.get(g, 0.0)
                gf = " + ".join(f"{f / 1e9:,.0f} {d}" for d, f in work.flops().items()) or "-"
                share = f"{floor / ms * 100:.0f} %" if ms else "-"
                mark = " **under 30 %**" if ms and floor / ms < 0.3 else ""
                print(f"| {g} | {cnt.get(g, 0)} | {gf} | {work.bytes() / 1e9:.2f} | {cf:.2f} | {bf:.2f} | {floor:.2f} | {ms:.2f} "
                      f"| {share}{mark} | {ms / wall * 100:.1f} % | {fl.bound()} |")
            nl = sum(cnt.values())
            gap_floor = nl * a.launch_us / 1000
            gaps = wall - total
            print(f"| kernels (sum) | {nl} | | | | | {fl_sum:.2f} | {total:.2f} | {fl_sum / total * 100:.0f} % | "
                  f"{total / wall * 100:.1f} % | |")
            print(f"| host gaps, idle (wall - sum) | | | | | | {gap_floor:.2f} | {gaps:.2f} | "
                  f"{gap_floor / gaps * 100 if gaps > 0 else 100:.0f} % | {gaps / wall * 100:.1f} % | launches |")
            print(f"| wall | | | | | | {fl_sum + gap_floor:.2f} | {wall:.2f} | {(fl_sum + gap_floor) / wall * 100:.0f} % "
                  f"| {n / (fl_sum + gap_floor) * 1000:,.0f} t/s at the floor | |")


def draft_bytes(entry, v, reqs=None):
    """(group, bytes) of one drafter launch; reqs: the requests the list drafts (its name's "N requests"), else the
    variant's rings."""
    M = num(r"_M(\d+)", v) or num(r"_R(\d+)", v, 8)
    H = num(r"_H(\d+)", v, 2048)
    if entry == "gemm_sm_rowsum":   # the 2-bit head past 8 rows: its rows' sums a 64-k group, read before the pass
        k = num(r"_K(\d+)", v)
        return "candidate pass (2-bit head)", M * k * 2 + M * k // 64 * 4
    if entry in ("gemm_sm", "gemm_sm_wide"):
        k, n, lay = num(r"_K(\d+)", v), num(r"_N(\d+)", v), num(r"_L(\d+)", v, 1)
        w = k * n * 288 / (16 * 64) if lay == 3 else k * n / 2 + k / 64 * n * 2
        b = w + M * k * 2 + M * n * 4
        if lay == 3:
            return "candidate pass (2-bit head)", b
        if n == 256:
            return "rescore, top-16, selector", b
        return "layer linears", b
    if entry in ("df_candidate_select1", "df_candidate_select2"):
        n, c = num(r"_N(\d+)", v), num(r"_K(\d+)", v, 64)
        return "top-64", M * n * 4 if entry.endswith("1") else M * ((n + 4095) // 4096) * c * 8 + M * c * 4
    if entry in ("df_rerank", "df_rerank_top", "df_rerank_merge", "df_select"):
        if entry == "df_rerank":
            return "rescore, top-16, selector", M * num(r"_C(\d+)", v, 64) * (num(r"_K(\d+)", v) * 16 + 4)
        if entry == "df_rerank_top":
            return "rescore, top-16, selector", M * num(r"_C(\d+)", v, 64) * 8 + M * 16 * 8
        return "rescore, top-16, selector", M * 16 * 8 * 2
    if entry in ("df_attn_part", "df_attn_reduce"):
        q, kv, d, r = num(r"Q(\d+)", v), num(r"KV(\d+)", v), num(r"_D(\d+)", v), num(r"_R(\d+)", v)
        # the partials {m, l, acc[D]} fp32 a q head, ring block of P positions and row: written by the part, read again
        # by the reduce
        parts = q * (r // num(r"_P(\d+)", v, 64)) * M * (d + 2) * 4
        if entry == "df_attn_part":
            # a request's own ring (its K and V, bf16): the batched forms (SEQS) bind four rings, eight at SEQS8 and M 64,
            # sixteen at SEQS16
            rings = 1
            if "_SEQS" in v:
                rings = 16 if v.endswith("_SEQS16") else 8 if v.endswith("_SEQS8") or M >= 64 else 4
                rings = min(reqs, rings) if reqs else rings
            return "attention + reduce", rings * r * kv * d * 2 * 2 + M * (q + 2 * kv) * d * 4 + parts
        return "attention + reduce", M * q * d * 4 * 2 + parts
    if entry == "df_norm":
        return "norms", M * H * (4 + 4 + 2)
    if entry == "gemv_bf16":   # DSpine's code bridge (a ROWG build's M is its group's rows; the weights read once)
        k, n = num(r"_K(\d+)", v), num(r"_N(\d+)", v)
        return "bridge linears (bf16)", k * n * 2 + M * k * 2 + M * n * 4
    if entry in ("tp_send", "tp_sum"):   # a tp card's all-reduce: its rows' fp32 sums over the link (tp_send's bytes)
        return "tp all-reduces", M * num(r"_K(\d+)", v) * 4 if entry == "tp_send" else 0
    I = num(r"_I(\d+)", v, 3 * H)
    if entry == "df_silu_mul":
        return "conv, q/k prep, SiLU, embed", M * I * 2 * 4 + M * I * 2
    return "conv, q/k prep, SiLU, embed", M * H * 4 * 3


def draft(a):
    lines = open(a.profile).read().splitlines()
    rx = re.compile(r"^launch draft (.+?)\s+([\d.]+) us\s+(\S+) (\S+) (\S+)$")
    lists = {}
    for l in lines:
        m = rx.match(l)
        if m:
            lists.setdefault(m.group(1), []).append(m.groups()[1:])
    if not lists:
        sys.exit("no 'launch draft' lines (qwen4_dflash_rounds ... --launches)")
    walls = {}
    for l in lines:
        m = re.match(r"^draft (.+?): ([\d.]+) ms wall", l)
        if m:
            walls[m.group(1)] = float(m.group(2))
    order = ["candidate pass (2-bit head)", "top-64", "rescore, top-16, selector", "attention + reduce",
             "layer linears", "bridge linears (bf16)", "tp all-reduces", "norms", "conv, q/k prep, SiLU, embed"]
    print(f"{a.profile}: the drafter's lists, floor at {a.gbs:g} GB/s")
    print("| list | group | launches | MB | floor ms | measured ms | floor / measured |")
    print("|---|---|---|---|---|---|---|")
    for name, ls in lists.items():
        us, by, n = defaultdict(float), defaultdict(float), defaultdict(int)
        reqs = num(r"^(\d+) requests", name)
        for t, _, entry, v in ls:
            g, b = draft_bytes(entry, v, reqs)
            us[g] += float(t)
            by[g] += b
            n[g] += 1
        fl_sum = 0.0
        for g in order + sorted(set(us) - set(order)):
            if g not in us:
                continue
            floor = by[g] / (a.gbs * 1e6)
            if g == "tp all-reduces":   # a crossing's fixed cost each (the send's launches), the bytes at the link's rate
                floor = sum(1 for _, _, e, _ in ls if e == "tp_send") * a.cross_us / 1000 + by[g] / (a.link_gbs * 1e6)
            fl_sum += floor
            print(f"| {name} | {g} | {n[g]} | {by[g] / 1e6:.1f} | {floor:.3f} | {us[g] / 1000:.3f} | "
                  f"{floor / (us[g] / 1000) * 100:.0f} % |")
        total = sum(us.values()) / 1000
        print(f"| {name} | launches (sum) | {len(ls)} | {sum(by.values()) / 1e6:.1f} | {fl_sum:.3f} | {total:.3f} | "
              f"{fl_sum / total * 100:.0f} % |")
        if name in walls:
            gap_floor = len(ls) * a.launch_us / 1000
            print(f"| {name} | wall (host gaps {walls[name] - total:.3f}) | | | {fl_sum + gap_floor:.3f} | "
                  f"{walls[name]:.3f} | {(fl_sum + gap_floor) / walls[name] * 100:.0f} % |")


MUSE = dict(H=6656, q=32, kv=2, hd=128, I=19968, V=202048, layers=52, window=2048, wgroup=256, kvgroup=32,
            draft=dict(q=32, kv=8, hd=128, I=19968, ring=2048, taps=5, rank=256))
MUSE_GROUPS = ["linears q|k|v|g", "linears o_proj", "linears gate|up", "linears down", "head", "unpacking the weights",
               "attention prep", "attention, sliding", "attention, global", "attention reduce + gate", "K and V widened",
               "norms, residual", "tp exchange", "SwiGLU", "embedding, taps",
               "drafter linears", "drafter convolutions (bf16 linears)", "drafter attention", "drafter norms, glue",
               "drafter top 16, selector", "other"]


def muse_launches(ls, depth, reqs, at=0):
    """(group, {dtype: FLOPs}, {memory: bytes}, crossings) of each launch (variant, entry, x, y, z) of a pass or list."""
    m, d = MUSE, MUSE["draft"]
    H, hd = m["H"], m["hd"]
    names = " ".join(v for v, *_ in ls)
    t = 2 if "KV1_" in names or re.search(r"_TP\b|_TP ", names + " ") else 1
    qn, kvn, I, V = m["q"] // t * hd, m["kv"] // t * hd, m["I"] // t, m["V"] // t
    i4k = lambda k, n: k * n / 2 + k / m["wgroup"] * n * 4       # codes, an fp16 scale and offset a 256-k group
    kv4 = 2 * (kvn / 2 + kvn / m["kvgroup"] * 4)                 # a position of a global layer's K and V
    out, pos, C, prev, rows, sub = [], at, 0, "", 0, 0
    for v, e, x, y, z in ls:
        M = num(r"_M(\d+)", v, rows) or rows
        f, b, cross = {}, {}, 0
        prompt = "_M4096_" in v or "_pf_" in v or v.startswith("pf_")
        if e == "muse_embed":
            g, rows = "embedding, taps", y
            if prompt:
                pos, C = pos + C, y
            b = dict(bytes=y * (i4k(H, 1) + H * 2))
        elif e in ("muse_sm_fq4", "muse_sm_bf16") or e.startswith("muse_sm_fq4"):
            col = 32 if "_C2" in v else 16
            n = x * col
            if e == "muse_sm_bf16":
                k, g, w = H, "drafter convolutions (bf16 linears)", H * n * 2
            else:
                k = H
                if n == V:
                    g = "head"
                elif prev in ("df_qkv_prep", "df_attn_part", "df_attn_reduce", "df_conv_prep", "df_silu_mul") or \
                        "drafter" in (out[-1][0] if out else ""):
                    g = "drafter linears"
                    k = d["q"] // t * d["hd"] if prev == "df_attn_reduce" else d["I"] // t if prev == "df_silu_mul" else H
                elif n == H:
                    k, g = (I, "linears down") if prev == "muse_swiglu_q_sg" else (qn, "linears o_proj")
                else:
                    g = "linears gate|up" if n == 2 * I else "linears q|k|v|g"
                w = i4k(k, n)
            r = 32 if "_M32" in v else 8 if v.endswith("_M8") else min(rows, 16) or 16
            f = dict(bf16=2.0 * r * k * n)
            b = dict(bytes=w + r * (k * 2 + n * 4))
        elif "pf_gemm" in e:
            n = y * (64 if "fq4" in e else 256)
            c = C
            if n == H:
                k, g = (I, "linears down") if prev.startswith("muse_swiglu") else (qn, "linears o_proj")
            else:
                k, g = H, "linears gate|up" if n == 2 * I else "linears q|k|v|g"
            i8 = "w4a8" in e
            f = {"int8" if i8 else "bf16": 2.0 * c * k * n}
            b = dict(bytes=(k * n * 2 if e == "pf_gemm" else i4k(k, n)) + c * (k * (1 if i8 else 2) + n * 2))
        elif e == "muse_dequant":
            g, b = "unpacking the weights", dict(bytes=i4k(y * 8, x * 256) + y * 8 * x * 256 * 2)
        elif e.startswith("muse_attn_prep"):
            g, w = "attention prep", (2 * qn + 2 * kvn) * (2 if prompt else 4)
            b = dict(bytes=y * (w + 2 * qn * 2 + (kv4 if "_W0" in v else 2 * kvn * 2)))
        elif e in ("muse_attn_decode", "muse_attn_decode_shared"):
            sl = "_W2048" in v
            n = min(depth, m["window"]) if sl else depth
            blocks = -(-n // 64) if sl else min(y, -(-n // 32))
            g = "attention, sliding" if sl else "attention, global"
            f = dict(bf16=M * n * (qn * 2 * 3))   # the scores, the values by a high and a low half of the weights
            b = dict(bytes=reqs * n * (2 * kvn * 2 if sl else kv4) + M * qn * 2 + M * qn // hd * blocks * (hd + 2) * 4)
        elif e.startswith("muse_attn_reduce"):
            sl = "_W2048" in v
            n = min(depth, m["window"]) if sl else depth
            blocks = -(-n // 64) if sl else min(256 * t, -(-n // 32))
            g, b = "attention reduce + gate", dict(bytes=M * (qn // hd * blocks * (hd + 2) * 4 + qn * 4))
        elif e in ("muse_quant_row", "muse_gate_q_tab"):
            c = y
            g, b = "attention reduce + gate", dict(bytes=c * qn * (4 if e == "muse_quant_row" else 5 if "_I8" in v else 6))
        elif e == "muse_kv_widen":
            g, b = "K and V widened", dict(bytes=x * 16 * (kv4 + 2 * kvn * 2))
        elif e == "muse_pf_flash_attn":
            sl = "_W2048" in v
            c = x * 2
            p0 = pos + (0 if sl else sub)   # a global layer's rows go in several launches
            cap = m["window"] if sl else 1 << 40
            keys = span(p0 + c, cap) - span(p0, cap)
            sub = 0 if sl or sub + c >= C else sub + c
            n = min(p0 + c, m["window"] + c) if sl else p0 + c
            g = "attention, sliding" if sl else "attention, global"
            f = dict(bf16=keys * qn * 4.0)
            b = dict(bytes=n * 2 * kvn * 2 + c * qn * 4)
        elif e.startswith("muse_post_a"):
            if e.endswith("_tp") and not prompt:
                g, b, cross = "tp exchange", dict(bytes=M * H * 6, link=M * H * 2), 1
            elif e.startswith("muse_post_add"):
                g = "norms, residual"
                b = dict(bytes=y * H * (2 * (2 if e.endswith("_tp") else 1) + 4 + (1 if "_I8" in v else 2)) + H * 8)
            else:
                g, b = "norms, residual", dict(bytes=M * H * 6)
        elif e == "muse_post_h":
            g, b = "norms, residual", dict(bytes=M * H * 6 + H * 8)
        elif e in ("muse_post_norm_q", "muse_norm_q"):
            c = y if prompt else M
            g, b = "norms, residual", dict(bytes=c * H * (3 if "_I8" in v else 4) + H * 4)
        elif e.startswith("muse_swiglu"):
            c = y
            g, b = "SwiGLU", dict(bytes=c * I * ((2 * 2 + (1 if "_I8" in v else 2)) if prompt else 10))
        elif e == "muse_head" or "argmax" in e:
            g, b = "head", dict(bytes=0 if "stage2" in e else y * V * (8 if e == "muse_head" else 4))
        elif e in ("muse_df_tap_copy", "muse_df_embed"):
            g, b = "embedding, taps", dict(bytes=y * H * (4 if e == "muse_df_tap_copy" else 6))
        elif e == "muse_df_mail_sum":
            g, b, cross = "tp exchange", dict(bytes=y * H * 8, link=y * H * 2), 1
        elif e in ("muse_df_topk_send", "muse_df_topk_merge"):
            g, b, cross = "tp exchange", dict(bytes=x * 16 * 8, link=x * 16 * 8), 1
        elif e in ("df_attn_part", "df_attn_reduce", "df_qkv_prep"):
            q, kv = d["q"] // t * d["hd"], d["kv"] // t * d["hd"]
            r = num(r"_M(\d+)", v, 16)
            parts = d["q"] // t * (d["ring"] // 64) * r * (d["hd"] + 2) * 4
            n = min(depth, d["ring"])
            g = "drafter attention"
            b = dict(bytes=dict(df_attn_part=(z if z > 1 else 1) * n * kv * 4 + r * q * 6 + parts,
                                df_attn_reduce=parts + r * (q * 4 + 2 * kv * 4 + q * 2),
                                df_qkv_prep=r * ((q + 2 * kv) * 4 + q * 10 + 2 * kv * 4))[e])
        elif e in ("df_norm", "df_conv_prep", "df_conv_add", "df_silu_mul"):
            r = y
            g = "drafter norms, glue"
            b = dict(bytes=r * (d["I"] // t * 10 if e == "df_silu_mul" else H * (10 if e == "df_norm" else 8 if e == "df_conv_prep" else 12)))
        elif e.startswith("df_topk") or e == "df_select":
            g, b = "drafter top 16, selector", dict(bytes=y * V * 4 if e.endswith("stage1") else 0)
        else:
            g = "other"
        if e.startswith("muse_") or e.startswith("df_") or "gemm" in e:
            if e != "muse_dequant":
                prev = e
        out.append((g, f, b, cross))
    return out, t


def recorded(a):
    ls = []
    for l in open(a.profile):
        w = l.split()
        if w and w[0] == "launch":
            ls.append((w[1], w[2], *map(int, re.split("[x,]", w[3])), float(w[4]), float(w[5])))
    work, t = muse_launches([l[:5] for l in ls], a.depth, a.requests or 1, a.at)
    peak = {"bf16": 32 * 2048 * a.ghz * 1e9, "int8": 2 * 32 * 2048 * a.ghz * 1e9}
    us, n, fl, fp, by = defaultdict(float), defaultdict(int), defaultdict(Floor), defaultdict(float), defaultdict(float)
    for (g, f, b, cross), l in zip(work, ls):
        us[g] += l[5]
        n[g] += 1
        fl[g].add(compute=sum(x / peak[d] for d, x in f.items()) * 1000, bytes=b.get("bytes", 0) / (a.gbs * 1e6),
                  link=b.get("link", 0) / (a.link_gbs * 1e6) + cross * a.cross_us / 1000, launches=a.launch_us / 1000)
        fp[g] += sum(f.values())
        by[g] += b.get("bytes", 0)
    total, idle = sum(us.values()) / 1000, sum(l[6] for l in ls) / 1000
    print(f"{open(a.profile).readline().strip(' #').strip()}; {'a tp card' if t == 2 else 'one card'}")
    print("| group | launches | GFLOP | MB | floor ms | measured ms | % of floor | over the floor, ms | bound by |")
    print("|---|---|---|---|---|---|---|---|---|")
    tot = 0.0
    for g in MUSE_GROUPS:
        if g in us:
            x, ms = fl[g].ms(), us[g] / 1000
            tot += x
            print(f"| {g} | {n[g]} | {fp[g] / 1e9:,.0f} | {by[g] / 1e6:,.0f} | {x:.2f} | {ms:.2f} | {x / ms * 100:.0f} % | "
                  f"{ms - x:.2f} | {fl[g].bound()} |")
    print(f"| launches (sum) | {len(ls)} | {sum(fp.values()) / 1e9:,.0f} | {sum(by.values()) / 1e6:,.0f} | {tot:.2f} | {total:.2f} | "
          f"{tot / total * 100:.0f} % | {total - tot:.2f} | |")
    print(f"| nothing ran on the card | | | | 0.00 | {idle:.2f} | | {idle:.2f} | |")
    sent = sum(l[3] * MUSE["H"] * 2 for l in ls if l[1] == "muse_post_add_q_tp")
    if sent:
        print(f"| (beside the launches: rows to the other card) | | | {sent / 1e6:,.0f} | {sent / (a.link_gbs * 1e6):.2f} | | | | link |")
    print(f"| start to end | | | | {tot:.2f} | {total + idle:.2f} | {tot / (total + idle) * 100:.0f} % | {total + idle - tot:.2f} | |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("--model", default="qwen4-35b-a3b", choices=sorted(set(MODELS) | set(PROMPT) | {"muse-glimmer-1.5"}))
    ap.add_argument("--device", default="0")
    ap.add_argument("--wall", type=float, help="the list's wall ms when the file has no wall line")
    ap.add_argument("--experts", type=float, help="distinct routed experts a layer")
    ap.add_argument("--gbs", type=float, default=600.0)
    ap.add_argument("--list", type=int, default=2048, help="the positions a QSA row attends")
    ap.add_argument("--depth", type=int, default=4096, help="the positions the QSA indexer scores (the prompt's length)")
    ap.add_argument("--cross-us", type=float, default=1.9,
                    help="a crossing's fixed cost (the fastest one measured, 16 KB in 3.7 us, less its bytes on the link)")
    ap.add_argument("--link-gbs", type=float, default=9.6, help="the cards' link, a direction (measured)")
    ap.add_argument("--host-gbs", type=float, default=12.0, help="a card's reads of host memory (measured 11.2-12.1)")
    ap.add_argument("--cache-gbs", type=float, default=3000.0,
                    help="--prompt: loads that hit the card's caches (measured ~3.0 TB/s in a gathered attention)")
    ap.add_argument("--launch-us", type=float, default=0.45,
                    help="a replayed list's launch with no work (measured 0.434-0.464 us)")
    ap.add_argument("--tp", action="store_true", help="Inkling: the profile is a tp card's (half the bytes)")
    ap.add_argument("--rows", type=int, help="the list size to read when the file holds several (default: the first)")
    ap.add_argument("--requests", type=int, help="a several-requests row list: its requests (each its own K, V and state)")
    ap.add_argument("--prompt", action="store_true", help="the prompt pass's profile (B70_PREFILL_PROFILE=2)")
    ap.add_argument("--int8", action="store_true", help="--prompt: the run's --prefill-backend l0-int8")
    ap.add_argument("--tps", help="--prompt: the unprofiled run's rate a length, 4096=10235,32768=9521")
    ap.add_argument("--routed-bits", type=int, default=4, choices=(3, 4),
                    help="--prompt, qwen4_exp: the routed experts' bits (3: Flash-Next's int3 export)")
    ap.add_argument("--ghz", type=float, default=2.8, help="--prompt: the clock the matrix peak is taken at")
    ap.add_argument("--chunk", type=int, default=4096, help="--prompt with no profile: the chunk rows")
    ap.add_argument("--draft", action="store_true", help="the DFlash drafter's lists (qwen4_dflash_rounds --launches)")
    ap.add_argument("--audio", action="store_true", help="--prompt: d1-Omni-2B's audio encoder (--audio-seconds runs)")
    ap.add_argument("--at", type=int, default=0, help="--recorded: the position of a prompt pass's first row")
    ap.add_argument("--recorded", action="store_true", help="the profile is a file of launch lines (Muse Glimmer 1.5)")
    a = ap.parse_args()
    if a.recorded:
        return recorded(a)
    if a.draft:
        return draft(a)
    if a.prompt:
        a.model = a.model if a.model in PROMPT else sys.exit(f"--prompt knows {sorted(PROMPT)}")
        a.device_n = int(a.device)
        return audio(a) if a.audio else prompt(a)
    if a.model == "inkling-2-mini":
        return inkling(a)
    model = use_model(a.model)
    global LIST, DEPTH, REQUESTS
    LIST, DEPTH, REQUESTS = a.list, a.depth, a.requests or 0
    lines = open(a.profile).read().splitlines()
    rx = re.compile(r"^launch (\d+)-row\s+([\d.]+) us\s+d(\d+) (\S+) (\S+) (\S+)")
    launches = [m.groups() for m in map(rx.match, lines) if m]
    if not launches:
        sys.exit("no launch lines (run the probe with --launches)")
    rows = a.rows or int(launches[0][0])
    launches = [l for l in launches if int(l[0]) == rows]
    if not launches:
        sys.exit(f"no {rows}-row launch lines")
    tp = any(l[2] == "1" for l in launches)
    wall = a.wall
    for l in lines:
        m = re.match(r"^%d-row list: ([\d.]+) ms wall" % rows, l)
        if m and wall is None:
            wall = float(m.group(1))
    if a.experts is not None:
        experts = a.experts
    elif a.model == "qwen4-35b-a3b":
        experts = 32.8 if rows <= 8 else 61.0
    else:
        experts = rows * model["top_k"]
    mine = [l for l in launches if l[2] == a.device]
    qsa_layers = {l[3] for l in mine if l[4] == "q4_qsa_attn"}
    attn_layers = {l[3] for l in mine if l[4] in ("attn_decode_v2", "attn_verify_dpas")}
    for _, _, _, _, entry, v in mine:
        if entry.startswith("gemm_sm"):
            SPLITS[num(r"_N(\d+)", v)] = num(r"_S(\d+)_L", v, 1)
    us, by, n, floor = defaultdict(float), defaultdict(float), defaultdict(int), defaultdict(Floor)
    mem = 0.0   # the floor of the bytes alone: the launches' own cost is the wall's row below
    for _, t, _, layer, entry, v in mine:
        g, b = launch_bytes(entry, v, rows, tp, experts)
        if g == "linear":
            if layer == "--":
                g = "head"   # the drafter's candidate pass beside the head
            elif layer in attn_layers:
                g = "attention linears"
            else:
                g = "QSA linears" if layer in qsa_layers else "GDN linears"
        link, crossings, host = off_card(entry, v, rows)
        at = dict(bytes=b / (a.gbs * 1e6), link=link / (a.link_gbs * 1e6) + crossings * a.cross_us / 1000,
                  host=host / (a.host_gbs * 1e6))
        mem += max(at.values())
        floor[g].add(launches=a.launch_us / 1000, **at)
        us[g] += float(t)
        by[g] += b
        n[g] += 1
    total = sum(us.values()) / 1000
    print(f"{a.profile} ({a.model}): {rows}-row list, {'tp card ' + a.device if tp else 'one card'}, {experts:g} routed experts a "
          f"layer, floor at {a.gbs:g} GB/s")
    print(f"| group | launches | MB a card | floor ms | measured ms | floor / measured | bound by |")
    print(f"|---|---|---|---|---|---|---|")
    order = ["MoE (routed + shared)", "HC", "MLP linears", "GDN linears", "GDN core", "QSA linears", "QSA core",
             "attention linears", "attention core", "head", "tp exchange", "norms, residual, SiLU", "PLE, taps",
             "host tables (embed, n-gram)"]
    fl_sum = 0.0
    for g in order + sorted(set(us) - set(order)):
        if g not in us:
            continue
        fl = floor[g].ms()
        fl_sum += fl
        share = fl / (us[g] / 1000)
        mark = " **under 60 %**" if share < 0.6 else ""
        print(f"| {g} | {n[g]} | {by[g] / 1e6:.1f} | {fl:.3f} | {us[g] / 1000:.3f} | {share * 100:.0f} %{mark} | "
              f"{floor[g].bound()} |")
    print(f"| launches (sum) | {len(mine)} | {sum(by.values()) / 1e6:.1f} | {fl_sum:.3f} | {total:.3f} | "
          f"{fl_sum / total * 100:.0f} % | |")
    if wall is not None:
        gap_floor = len(mine) * a.launch_us / 1000
        gaps = wall - total
        mark = " **under 60 %**" if gaps > 0 and gap_floor / gaps < 0.6 else ""
        print(f"| host gaps (wall - sum) | | | {gap_floor:.3f} | {gaps:.3f} | "
              f"{gap_floor / gaps * 100 if gaps > 0 else 100:.0f} %{mark} | launches |")
        print(f"| wall | | | {mem + gap_floor:.3f} | {wall:.3f} | {(mem + gap_floor) / wall * 100:.0f} % | |")


if __name__ == "__main__":
    main()
