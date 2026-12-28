#!/usr/bin/env python3
"""the CPU reference of the Qwen4 family: Qwen3.8-Flash-Next (`qwen4_exp`), Qwen4-MoE (`qwen4_moe`, Qwen4-Exp's
classes) and the dense Qwen4 (`qwen4`: no PLE, a dense SwiGLU MLP), F1.

The model is the family's own `Qwen4ExpForCausalLM` / `Qwen4MoeForCausalLM` / `Qwen4ForCausalLM` from transformers
5.26 (the first release with Qwen4; refused on any other release line) built on `meta` from the checkpoint's text config and LAYER-STREAMED (stream.py: the
embedding, lm_head and final mixer resident, each decoder layer materialised by a forward pre-hook
and dropped after). Three pieces a plain layer-streamed reference does not need:

  1. the PLE n-gram table is never materialised (102.4 GB bf16): `ple.ple_embedding.ngram_embedding`
     is replaced by a lookup that reads the 16 rows a token by mmap - from the checkpoint's shards
     (`ngram_embedding.shard_K.weight`) or from int8 file (`--ple int8:<dir>`, the engine-format
     reference). transformers' own hash computes the row ids (the buffers come from the checkpoint);
     a gather has no rounding, so the forward is the materialised model's.
  2. the QSA indexer caches each complete block's compressed key (fp32 mean of its 4 raw keys ->
     bf16 -> k_layernorm -> RoPE at the block's first position, M:757-766) once per cache instead of
     recomputing every block for every query (transformers' per-query loop, O(T^2) per layer). The ops
     per block are the same ops, and the per-query scores are the same matmul at the same shapes, so
     the selection and the attention are transformers' bit for bit (test_qwen4exp_ref.py).
  3. (MoE models) routed experts are dequantised on demand (LazyExperts) from any of the forms: the
     original's fused bf16 `mlp.experts.gate_up_proj` / `down_proj` (sliced per expert), our
     per-expert int4 `qweight` / `scales` (g64, stream.dequant_t: bf16(float(q - 8) x float(scale))), the
     tiny model's per-expert `.weight`.

Both name forms are read: the real checkpoints' `model.language_model.*` (Qwen4ExpForConditional-
Generation) and the tiny model's `model.layers.*` (qwen4_exp_text); `mtp.*` and `model.visual.*` are
not part of the text model (the MTP head is qwen4exp_mtp.py).

    qwen4exp_ref.py run <snapshot> --prompt <ids> --out <p>.golden.safetensors [--gen 32] [--layers N]
                        [--ple bf16|bf16:<snapshot>|int8:<dir>] [--chunk C] [--logits-tail L] [--act-tail A]
                        [--force <ids>]   (the continuation teacher-forced on these ids; `tokens` = them)
                        [--expert-override <file> ...]   (chosen layers' routed experts from these files, below)
        `run` writes <out>.ckpt after each prompt chunk; the same command run again continues from it (same arguments),
        and the file is deleted when <out> is written. `run --device xpu` runs the fp32 math on that GPU (device.py),
        the weights streamed as `forced` streams them; each recorded row goes to host memory as it is made, so only
        the cache and one chunk's activations stay on the card. A GPU run takes no CPU reference lock.
    qwen4exp_ref.py forced <snapshot> --dir <contexts> --out <dir> [--device cpu|xpu] [--dtype fp32] [--lm-head int8]
                        [--layers N] [--ple ...] [--expert-override <file> ...]
        every <key>.prompt.ids + <key>.force.ids of --dir in one layer-major pass, the continuation teacher-forced in
        it (cmd_forced); <key>.golden.safetensors as `run --force --act-tail 0 --logits-tail 1` writes it. On a GPU
        (device.py: fp32 pinned and checked) a layer's int4 weights cross PCIe once for all the contexts and are
        dequantised there; only the routed experts are read. A GPU run takes no CPU reference lock.
    qwen4exp_ref.py ppl <snapshot> [--text NAME=FILE ...] [--ids NAME=FILE ...] [--layers N] [--max-tokens T]
    qwen4exp_ref.py kv8 <snapshot> --ids NAME=PROMPT[+CONT] [...] --out <dir> [--arms bf16,int8,f32attn] [--row0 R]
                        (the int8 KV cache's flips against bf16 KV beside an fp32-attention control, cmd_kv8)
    qwen4exp_ref.py trace <snapshot> --source NAME:IDS [...] [--opencode DIR] --out <dir> [--layers N]
    qwen4exp_ref.py hfcheck <snapshot> --layers N [--prompt <ids>] [--n 2100] [--gen 4]
    qwen4exp_ref.py image <snapshot> --image <file> [...] --question TEXT --out <p>.json [--gen 8] [--dtype bf16|fp32]
                        [--hc int8] [--lm-head int8]
                        (one chat request, thinking off: the images then the question, the pads expanded to the
                        features of the vision tower in --dtype, M-RoPE positions as transformers computes them;
                        greedy, each token's top 5 logits and the first-second margin; the json also holds the
                        expanded prompt ids, the positions [3][T] and the rope delta: qwen4exp_image_oracle_test)
    qwen4exp_ref.py facts <snapshot> [--qwen38-tokenizer FILE]

`run`'s golden layout (bf16 activations are the rows from `act_row0`, metadata, to the end; logits from
`logits_row0`):
    H.L<l>        bf16 [A][hc*H]   the 4-stream residual after layer l (prompt tail + every generated row)
    mixer.L<l>    bf16 [A][H]      the GDN / QSA output
    moe.L<l>      bf16 [A][H]      the MoE block's output (routed + gated shared)
    route.ids.L<l> i32 [T+gen][k]  the router's top-k in ITS order (descending p: the combine's slot order)
    route.w.L<l>  f32  [T+gen][k]  the renormalised weights as the experts get them (bf16, widened)
    route.gap.L<l> f32 [T+gen]     p(k) - p(k+1) of the fp32 softmax (0 = an exact tie at the cut)
    qsa.sel.L<l>  i32  [R][512]    QSA layers: rows p >= 2051 (qsa_row0), the selected block ids ascending
    qsa.gap.L<l>  f32  [T+gen]     the 512th - 513th block score (+inf where <= 512 blocks are complete)
    qsa.score.L<l> f32 [R][Nmax]   the rows of qsa.sel: every complete block's fp32 score (n = (p + 1) // 4; -1 past n)
    route.top.ids.L<l> i32 [T+gen][16]  the fp32 softmax's top 16 experts (descending p), route.top.p.L<l> f32 [T+gen][16]
                                   their p - with qsa.score the golden gates' score judge (qwen4exp_golden_test: a
                                   differing selection / route is a rounding swap when the scores agree)
    route.top.logit.L<l> f32 [T+gen][16]  those 16 experts' router logits (route.top.ids' order) - the MoE gates'
                                   one-ulp rule (a swap at the cut within one bf16 ulp of the top_k-th logit)
    ple.ids       i64  [T+gen][16] the 16 n-gram rows each token read
    logits        f32  [Lr][V]     rows logits_row0 .. T+gen-1
    tokens        i32  [gen]       greedy;   nll f32 [T-1] the prompt's teacher-forced NLL

--expert-override: a safetensors file holding, for each layer l it names, `layers.<l>.gate_up_proj` f32 [E][2I][H]
(gate rows first) and `layers.<l>.down_proj` f32 [E][H][I] - dequantised, un-rotated weights of another expert form
(expert_forms.py --overrides writes them). Those layers' routed experts are read from it instead of the checkpoint;
every other tensor is the checkpoint's. A layer in two files is refused.

With --state-dump --engine-routes, the f32 judge replays the captured set/order only for exact sets or
actual swaps within one bf16 ulp of the f32 router cut. Weights are recomputed from the f32 softmax.
Rejected swaps stay unforced. route.{judge,span,ulp,cut}.L<l> covers every prompt/generated row;
engine.trace.{spec,path} and engine.route.ids.L<l> preserve capture identity. Staging state.spec v3
cannot be used directly by a gate: qwen4exp_align.py packages both paths as a paired v2 judge with
the original f32 continuation as the common teacher-forced context.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import struct  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import importlib.util as _ilu  # noqa: E402

# tools/oracle/cpu_bf16.py: fp32 GEMMs rounded to bf16 on a CPU without bf16 units (loaded by path: _HERE is off sys.path)
_spec = _ilu.spec_from_file_location("cpu_bf16", os.path.join(_HERE, "cpu_bf16.py"))
cpu_bf16 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(cpu_bf16)
import torch.nn.functional as F  # noqa: E402

PINNED_TRANSFORMERS = "5.26."        # the release line this restates: the first with Qwen4
DEFAULT_EXPERTS = "grouped_mm"       # the default for Qwen4ExpTextExperts (qwen4exp_tiny_check.py)
ROUTE_TOP = 16                       # route.top.*: the fp32 softmax's top 16 a row (the gates' routing judge)
QSA_DENSE_ROWS = 2051                # rows p <= 2050 see <= 2051 positions: QSA selects all of them


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"q4exp_{name}", os.path.join(_HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_stream = _load("stream")
facts = _load("qwen4exp_facts")


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(2)


def require_version() -> None:
    import transformers
    if not transformers.__version__.startswith(PINNED_TRANSFORMERS):
        raise RuntimeError(f"qwen4exp_ref restates transformers {PINNED_TRANSFORMERS}x's Qwen4 family; this is "
                           f"{transformers.__version__} ({os.path.dirname(transformers.__file__)}) - run it on a "
                           f"Python with transformers 5.26 (the quantize scripts' VENVPY)")


def transformers_version() -> str:
    import transformers
    return transformers.__version__


# The family a config belongs to: its transformers package and class prefix. Qwen4-MoE's classes are Qwen4-Exp's under
# a new name; the dense Qwen4's decoder layer has no `ple` and a dense MLP. text_config sets FAMILY for the run.
FAMILIES = {"qwen4_exp": "Qwen4Exp", "qwen4_moe": "Qwen4Moe", "qwen4": "Qwen4"}
FAMILY = "qwen4_exp"


def family_of(raw: dict) -> str:
    """config.json's family: the wrapper's model_type, or a text-only export's without its "_text"."""
    t = raw.get("model_type") or (raw.get("text_config") or {}).get("model_type") or ""
    f = t[:-len("_text")] if t.endswith("_text") else t
    if f not in FAMILIES:
        die(f"model_type {t!r} is not one of {sorted(FAMILIES)} (or their _text forms)")
    return f


def mq():
    require_version()
    return importlib.import_module(f"transformers.models.{FAMILY}.modeling_{FAMILY}")


def Q(name: str):
    """The current family's class `<prefix><name>` (Q("ForCausalLM") -> Qwen4ForCausalLM on the dense model)."""
    return getattr(mq(), FAMILIES[FAMILY] + name)


def ple_layer_ids(tc) -> list[int]:
    """The config's PLE layers (one-indexed); [] for a model without them (the dense Qwen4 has no such key)."""
    return list(getattr(tc, "ple_layer_ids", None) or [])


# ------------------------------------------------------------------------------------------------
# the config

def read_config(snapshot: str) -> dict:
    with open(os.path.join(snapshot, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def text_config_dict(raw: dict) -> dict:
    d = dict(raw["text_config"] if "text_config" in raw else raw)
    d.pop("quantization_config", None)
    return d


def text_config(snapshot: str, layers: int | None = None, experts: str = DEFAULT_EXPERTS,
                dtype: torch.dtype = torch.bfloat16, raw: dict | None = None):
    """config.json's text_config (or the tiny's top level) -> the family's text config the reference builds
    (Qwen4ExpTextConfig, Qwen4MoeTextConfig or Qwen4TextConfig; FAMILY set from it).

    layers=N truncates num_hidden_layers and layer_types[:N] (--layers N: the engine loads
    layers [0, N), then the final mixer and the head). ple_layer_ids are ONE-indexed (M:1284), so N must
    keep them inside: N >= max(ple_layer_ids) (C:239-245)."""
    global FAMILY
    require_version()
    raw = raw if raw is not None else read_config(snapshot)
    FAMILY = family_of(raw)
    cfg_mod = importlib.import_module(f"transformers.models.{FAMILY}.configuration_{FAMILY}")
    d = text_config_dict(raw)
    if layers is not None:
        n = d["num_hidden_layers"]
        ple = d.get("ple_layer_ids") or []
        if not 1 <= layers <= n:
            die(f"--layers {layers}: the checkpoint has {n}")
        if ple and layers < max(ple):
            die(f"--layers {layers} drops the PLE layer: ple_layer_ids {ple} are one-indexed (layer_idx "
                f"{max(ple) - 1}), so N >= {max(ple)}")
        d["num_hidden_layers"] = layers
        if d.get("layer_types") is not None:
            d["layer_types"] = list(d["layer_types"][:layers])
    d.pop("model_type", None)
    tc = getattr(cfg_mod, FAMILIES[FAMILY] + "TextConfig")(**d)
    tc.q4_dense = tc.intermediate_size if FAMILY == "qwen4" else 0   # the dense MLP's width (0: a MoE model)
    if tc.q4_dense:   # the MoE keys the run's bookkeeping reads (none of them reaches the dense model)
        tc.num_experts, tc.num_experts_per_tok, tc.moe_intermediate_size, tc.norm_topk_prob = 0, 0, 0, True
    if tc.tie_word_embeddings:
        die("tie_word_embeddings is true; the family ships a separate lm_head")
    tc._attn_implementation = "eager"          # fp32 softmax over the masked row: the contract
    # the dense model has no experts: transformers refuses an experts implementation on its class (None: its default)
    tc._experts_implementation = None if tc.q4_dense else experts
    tc.dtype = dtype
    return tc


def require_cacheable(tc) -> None:
    """A cached run (run / ppl / hfcheck / trace) needs an indexed_attention layer among the first N:
    transformers 5.24's DynamicCache takes the sequence length from an attention layer
    (cache_utils.py:1756), so --layers N < 4 can only be run uncached."""
    if "indexed_attention" not in tc.layer_types:
        die(f"--layers {tc.num_hidden_layers}: no indexed_attention layer among them - transformers' DynamicCache "
            f"needs one for the sequence length (cache_utils.py:1756); a cached run needs N past the first QSA "
            f"layer (N >= 4 on this model)")


def lm_prefix(names) -> str:
    """The text model's checkpoint prefix: the real checkpoints' `model.language_model.`, the tiny's `model.`."""
    return "model.language_model." if any(n.startswith("model.language_model.") for n in names) else "model."


def model_name(ckpt: str) -> str:
    return "model." + ckpt[len("model.language_model."):] if ckpt.startswith("model.language_model.") else ckpt


# ------------------------------------------------------------------------------------------------
# expected names: what synthetic checkpoints write and the loader requires

GDN_LINEARS = ("in_proj_qkv", "in_proj_z", "out_proj")
QSA_LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj")
SHARED_LINEARS = ("gate_proj", "up_proj", "down_proj")
INT4 = (".qweight", ".qzeros", ".scales")
# forced --bf16's groups: the int4 linears under each prefix of a layer (routed: the lazy experts)
BF16_GROUPS = {"shared": "mlp.shared_expert.", "qsa": "self_attn.", "gdn": "linear_attn.", "routed": ""}


def expected_names(tc, form: str, mtp: bool = True, head_q: bool = False, mtp_q: bool = False) -> list[str]:
    """Every text-model tensor of a checkpoint in `form` (vision excluded):
      "bf16"  the original: fused routed experts `mlp.experts.gate_up_proj` / `down_proj`, all bf16
      "ours": per-expert int4 g64 experts, and int4 for the shared experts, QSA q/k/v/o and
              GDN in_proj_qkv / in_proj_z / out_proj; everything else bf16 (ple ignored); the MTP head bf16 with
              per-expert `.weight` experts (open)
      "tiny"  qikp/tiny-random-...: `model.layers.*` prefix, per-expert `.weight` experts
    `mtp` adds the head's `mtp.*` (the original's and ours; the tiny has none). export
    (the quantizer repo's tools/quantize/quantize_qwen4exp.sh): "ours" with `head_q` (`lm_head` int4) and `mtp_q` (the MTP head's
    routed experts int4, the rest of the head bf16)."""
    if form not in ("bf16", "ours", "tiny"):
        raise ValueError(form)
    P = "model." if form == "tiny" else "model.language_model."
    E = tc.num_experts
    parts = getattr(tc, "split_ngram_parts", 512)

    def lin(base: str, quant: bool) -> list[str]:
        return [base + s for s in INT4] if quant else [base + ".weight"]

    def hc(base: str, inject: bool) -> list[str]:
        out = [base + ".hc_norm.weight", base + ".input_mix_weight_down.weight", base + ".input_mix_weight_up.weight"]
        return out + ([base + ".block_inject_weight.weight"] if inject else [])

    def moe(base: str, experts_form: str, shared_q: bool) -> list[str]:
        out = [base + "mlp.gate.weight", base + "mlp.shared_expert_gate.weight"]
        for s in SHARED_LINEARS:
            out += lin(f"{base}mlp.shared_expert.{s}", shared_q)
        if experts_form == "fused":
            out += [base + "mlp.experts.gate_up_proj", base + "mlp.experts.down_proj"]
        else:
            for e in range(E):
                for s in SHARED_LINEARS:
                    out += lin(f"{base}mlp.experts.{e}.{s}", experts_form == "int4")
        return out

    def qsa(base: str, quant: bool) -> list[str]:
        out = [base + "self_attn.q_norm.weight", base + "self_attn.k_norm.weight",
               base + "self_attn.indexer.index_qk_proj.weight", base + "self_attn.indexer.q_layernorm.weight",
               base + "self_attn.indexer.k_layernorm.weight"]
        for s in QSA_LINEARS:
            out += lin(f"{base}self_attn.{s}", quant)
        return out

    q_dense = form == "ours"
    ex_form = {"bf16": "fused", "ours": "int4", "tiny": "weight"}[form]
    dense_w = getattr(tc, "q4_dense", 0)   # a dense model: mlp.{gate,up,down}_proj in the dense projections' form

    def mlp(base: str, experts_form: str, shared_q: bool, quant: bool) -> list[str]:
        if dense_w:
            return [n for s in SHARED_LINEARS for n in lin(f"{base}mlp.{s}", quant)]
        return moe(base, experts_form, shared_q)

    names = [P + "embed_tokens.weight"] + lin("lm_head", head_q) + hc(P + "hyper_connection_mixer", False)
    ple_layers = {i - 1 for i in ple_layer_ids(tc)}
    for i, t in enumerate(tc.layer_types):
        b = f"{P}layers.{i}."
        names += hc(b + "attn_hyper_connection", True) + hc(b + "mlp_hyper_connection", True)
        names += mlp(b, ex_form, q_dense, q_dense)
        if t == "linear_attention":
            names += [b + "linear_attn.A_log", b + "linear_attn.dt_bias", b + "linear_attn.conv1d.weight",
                      b + "linear_attn.norm.weight", b + "linear_attn.in_proj_a.weight", b + "linear_attn.in_proj_b.weight"]
            for s in GDN_LINEARS:
                names += lin(f"{b}linear_attn.{s}", q_dense)
        else:
            names += qsa(b, q_dense)
        if i in ple_layers:
            p = b + "ple."
            names += [p + "conv1d.weight", p + "key_proj.weight", p + "value_proj.weight", p + "norm_conv.weight",
                      p + "norm_key.weight", p + "norm_query.weight", p + "ple_embedding.layer_multipliers",
                      p + "ple_embedding.ngram_heads_vocab_sizes", p + "ple_embedding.ngram_heads_offsets"]
            names += [f"{p}ple_embedding.ngram_embedding.shard_{k}.weight" for k in range(parts)]
    if mtp and form != "tiny":
        b = "mtp.layers.0."
        names += ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.pre_fc_norm_embedding.weight",
                  "mtp.pre_fc_norm_hidden.weight"] + hc("mtp.hyper_connection_mixer", False)
        names += hc(b + "attn_hyper_connection", True) + hc(b + "mlp_hyper_connection", True)
        names += mlp(b, "fused" if form == "bf16" else ("int4" if mtp_q else "weight"), False, False) + qsa(b, False)
    return names


# ------------------------------------------------------------------------------------------------
# the checkpoint

class Ckpt:
    """Name -> tensor over a snapshot's shards (index or a single model.safetensors), plus raw mmaps."""

    def __init__(self, snapshot: str):
        from safetensors import safe_open
        self.dir = snapshot
        idx = os.path.join(snapshot, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx, encoding="utf-8") as f:
                self.wm = json.load(f)["weight_map"]
            # the bf16 n-gram table's shards are left out of a download (the engine's int8 PLE file replaces them)
            self.wm = {k: v for k, v in self.wm.items()
                       if ".ngram_embedding.shard_" not in k or os.path.exists(os.path.join(snapshot, v))}
        else:
            with safe_open(os.path.join(snapshot, "model.safetensors"), framework="pt") as h:
                self.wm = {k: "model.safetensors" for k in h.keys()}
        self.h = {fn: safe_open(os.path.join(snapshot, fn), framework="pt", device="cpu")
                  for fn in sorted(set(self.wm.values()))}
        self._hdr: dict[str, dict] = {}
        self._maps: dict[str, np.memmap] = {}

    def __contains__(self, k: str) -> bool:
        return k in self.wm

    def keys(self):
        return self.wm.keys()

    def get(self, k: str) -> torch.Tensor:
        return self.h[self.wm[k]].get_tensor(k)

    def get_rows(self, k: str, a: int, b: int) -> torch.Tensor:
        return self.h[self.wm[k]].get_slice(k)[a:b]

    def mmap(self, k: str) -> np.ndarray:
        """The tensor's bytes as a read-only numpy memmap (bf16 as uint16): rows by fancy indexing."""
        fn = self.wm[k]
        if fn not in self._hdr:
            with open(os.path.join(self.dir, fn), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._hdr[fn] = dict(json.loads(f.read(n)), __start__=8 + n)
        e, s = self._hdr[fn][k], self._hdr[fn]["__start__"]
        dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I8": np.int8, "I64": np.int64}[e["dtype"]]
        a, b = e["data_offsets"]
        # One map per FILE, the tensor a view into it: mmap.mmap dups the descriptor, so a map per tensor would hold one
        # open file per PLE shard and run the process out of descriptors.
        if fn not in self._maps:
            self._maps[fn] = np.memmap(os.path.join(self.dir, fn), dtype=np.uint8, mode="r")
        return self._maps[fn][s + a:s + b].view(dt).reshape(tuple(e["shape"])), e["dtype"]


def to_device(t: torch.Tensor, device) -> torch.Tensor:
    """t on `device`. A host tensor read from a safetensors file is a view of the file's mapping; a copy to a card
    reads an ordinary host allocation instead (a copy from mapped pages faulted the card's copy engine)."""
    if device is None or torch.device(device).type == "cpu" or t.device.type != "cpu":
        return t.to(device)
    return t.clone().to(device)


def _cast(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return t.to(dtype) if t.is_floating_point() and t.dtype != dtype else t


def _dequant(ck: Ckpt, base: str, checked: set, dtype=torch.bfloat16, device=None) -> torch.Tensor:
    """`base`.{qweight, scales, qzeros} -> the nn.Linear weight [N][K] bf16: bf16(float(q - 8) x float(scale)),
    the group size from the scales' shape (64). qzeros must be the sym constant. fp32 on `device`: the int4 bytes are
    moved and widened there (the product is exact in fp32, so every device computes the same weight). An int8 linear
    (the W8A16 export: qzeros four codes a word, 0x7F7F7F7F) is (q - 128) x scale through _dequant_bits."""
    qw, sc = ck.get(base + ".qweight"), ck.get(base + ".scales")
    qz = ck.get(base + ".qzeros")
    if qz.shape[1] * 4 == sc.shape[1]:
        if base not in checked and not bool((qz == 0x7F7F7F7F).all()):
            die(f"{base}.qzeros is not 0x7F7F7F7F: not symmetric int8 (the engine's rule is (q - 128) x scale)")
        checked.add(base)
        return _cast(_dequant_bits(ck, base, 8, torch.float32, device), dtype)
    g = qw.shape[0] * 8 // sc.shape[0]
    if base not in checked:
        if not bool((qz == 0x77777777).all()):
            die(f"{base}.qzeros is not 0x77777777: not symmetric int4 (the engine's rule is (q - 8) x scale)")
    if dtype == torch.float32:
        # Keep the int4 x scale product: widening dequant_t's bf16 output loses the reference's precision.
        qw, sc = to_device(qw, device), to_device(sc, device)
        q = ((qw.unsqueeze(1) >> (4 * torch.arange(8, device=qw.device).view(1, 8, 1))) & 15).reshape(-1, qw.shape[1])
        out = ((q.float() - 8).reshape(sc.shape[0], g, -1) * sc.float().unsqueeze(1)).flatten(0, 1).t().contiguous()
    else:
        out = _stream.dequant_t(qw, sc, g, check=base not in checked)
    checked.add(base)
    return out


def _dequant_bits(ck: "Ckpt", base: str, bits: int, dtype=torch.bfloat16, device=None) -> torch.Tensor:
    """Any-width GPTQ bit stream: qweight I32 [K*bits/32][N] -> W [N][K] = (q - 2^(bits-1)) x scale (qzeros the
    symmetric constant, checked like _dequant's). bits 3 packs ten-and-two-thirds codes a word across three-word
    runs. fp32 on `device` keeps the product exact; any other dtype dequantises in fp32 and casts once."""
    qw, sc = ck.get(base + ".qweight"), ck.get(base + ".scales")
    K = qw.shape[0] * 32 // bits
    bitpos = torch.arange(K) * bits
    word, off = bitpos // 32, bitpos % 32
    w = qw.to(torch.int64) & 0xFFFFFFFF
    v = w[word] >> off.unsqueeze(1)
    spill = off + bits > 32
    if spill.any():
        nxt = w[torch.clamp(word + 1, max=w.shape[0] - 1)] << (32 - off).unsqueeze(1)
        v = torch.where(spill.unsqueeze(1), v | nxt, v)
    q = (v & ((1 << bits) - 1)).float() - (1 << (bits - 1))
    g = K // sc.shape[0]
    out = (q.view(sc.shape[0], g, -1) * sc.float().unsqueeze(1)).flatten(0, 1).t().contiguous()
    return out.to(device) if device is not None else out


def hadamard(n: int) -> torch.Tensor:
    """The n x n Sylvester Hadamard / sqrt(n) (orthonormal, symmetric): the expert_rotation's `hadamard` block."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def rot_back(W: torch.Tensor, block: int) -> torch.Tensor:
    """W [N][K] stored as W' = W R (R block-diagonal H_block over the input) -> W = W' R^T = W' R (R symmetric)."""
    b = block
    sh = W.shape
    H = hadamard(b).to(device=W.device, dtype=W.dtype)
    return (W.reshape(sh[0], sh[1] // b, b) @ H).reshape(sh)


def layer_state(ck: Ckpt, keys, dtype: torch.dtype, checked: set, device=None) -> dict[str, torch.Tensor]:
    """Checkpoint names -> model tensors (int4 dequantised, floats cast to the model's dtype), on `device`."""
    sd = {}
    for k in keys:
        if k.endswith((".scales", ".qzeros")):
            continue
        if k.endswith(".qweight"):
            b = k[: -len(".qweight")]
            sd[model_name(b) + ".weight"] = _cast(_dequant(ck, b, checked, dtype, device), dtype).to(device)
        else:
            sd[model_name(k)] = _cast(to_device(ck.get(k), device), dtype)
    return sd


class LazyExperts:
    """One shared [E][2I][H] / [E][H][I] pair, a layer's routed
    experts filled on demand by a pre-hook on `mlp.experts` (it receives top_k_index). Neither experts
    implementation reads an expert no token routes to, so the result is the materialised model's.
    Forms per layer: fused bf16 (sliced), per-expert int4 (dequant_t), per-expert `.weight` (the tiny)."""

    def __init__(self, ck: Ckpt, tc, prefix: str, keep=(), dtype=None, override=(), device=None,
                 bf16_from: "Ckpt | None" = None, bf16_layers=(), qc: dict | None = None):
        from safetensors import safe_open
        self.ck, self.tc, self.prefix = ck, tc, prefix
        self.qc = qc or {}                                # the export's quantization_config (expert_rotation)
        self.bf16_from, self.bf16_layers = bf16_from, set(bf16_layers)
        self.dtype = dtype or tc.dtype
        self.device = device
        E, I, H = tc.num_experts, tc.moe_intermediate_size, tc.hidden_size
        self.I = I
        self.shape = ((E, 2 * I, H), (E, H, I))
        self.keep = set(keep)
        self.gate_up = torch.empty(*self.shape[0], dtype=self.dtype, device=device)
        self.down = torch.empty(*self.shape[1], dtype=self.dtype, device=device)
        self.own: dict[int, tuple] = {}
        self.lock = threading.Lock()
        self.filled = 0
        self.checked: set[str] = set()
        self.layer: int | None = None
        self.have: set[int] = set()
        self.override: dict[int, object] = {}             # layer -> the safe_open handle holding its experts
        for path in override:
            h = safe_open(path, framework="pt", device="cpu")
            for k in h.keys():
                mm = re.fullmatch(r"layers\.(\d+)\.(gate_up_proj|down_proj)", k)
                if not mm:
                    die(f"--expert-override {path}: unexpected tensor {k}")
                l = int(mm.group(1))
                shape = tuple(h.get_slice(k).get_shape())
                want = self.shape[0] if mm.group(2) == "gate_up_proj" else self.shape[1]
                if shape != want:
                    die(f"--expert-override {path}: {k} is {list(shape)}, expected {list(want)}")
                if self.override.get(l, h) is not h:
                    die(f"--expert-override: layer {l} is in two files")
                self.override[l] = h
        for l, h in self.override.items():
            if f"layers.{l}.gate_up_proj" not in h.keys() or f"layers.{l}.down_proj" not in h.keys():
                die(f"--expert-override: layer {l} needs both gate_up_proj and down_proj")

    def tensors(self, layer: int):
        if layer not in self.keep:
            return self.gate_up, self.down
        with self.lock:
            if layer not in self.own:
                self.own[layer] = (torch.empty(*self.shape[0], dtype=self.dtype, device=self.device),
                                   torch.empty(*self.shape[1], dtype=self.dtype, device=self.device), set())
            return self.own[layer][:2]

    def buffers(self, layer: int):
        if layer in self.keep:
            self.tensors(layer)
            return self.own[layer]
        if layer != self.layer:
            self.layer, self.have = layer, set()
        return self.gate_up, self.down, self.have

    def expert(self, layer: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(gate_up [2I][H] gate rows first, down [H][I]) of expert e, in the model's dtype."""
        if layer in self.override:
            h = self.override[layer]
            return (_cast(h.get_slice(f"layers.{layer}.gate_up_proj")[e:e + 1][0], self.dtype),
                    _cast(h.get_slice(f"layers.{layer}.down_proj")[e:e + 1][0], self.dtype))
        b = f"{self.prefix}{layer}.mlp.experts."
        ck, I = (self.bf16_from if layer in self.bf16_layers else self.ck), self.I
        if b + "gate_up_proj" in ck:                      # the original: fused, gate then up (M:965)
            gu = ck.get_rows(b + "gate_up_proj", e, e + 1)[0]
            dn = ck.get_rows(b + "down_proj", e, e + 1)[0]
            return _cast(gu, self.dtype), _cast(dn, self.dtype)
        if f"{b}{e}.gate_proj.qweight" in ck:
            base = f"{b}{e}.gate_proj"
            # the width the stream was packed at (qweight [H x bits / 32][I]), as the engine reads it: a partial
            # export's rule names int3 for every layer's experts while its later layers stay int4
            bits = ck.h[ck.wm[base + ".qweight"]].get_slice(base + ".qweight").get_shape()[0] * 32 // self.tc.hidden_size
            if bits == 4:
                g, u, d = (_dequant(ck, f"{b}{e}.{s}", self.checked, self.dtype, self.device)
                           for s in SHARED_LINEARS)
            else:
                rot = (self.qc.get("expert_rotation") or {})
                block = rot.get("block", 128) if rot.get("type") == "hadamard" else 0
                if bits == 3 and rot.get("type") != "hadamard":
                    die(f"{base}: bits {bits} without an expert_rotation the reference reads")
                def wq(s):
                    W = _dequant_bits(ck, f"{b}{e}.{s}", bits, torch.float32, self.device)
                    if block:
                        W = rot_back(W, block)
                    return _cast(W, self.dtype)
                g, u, d = (wq(s) for s in SHARED_LINEARS)
        elif f"{b}{e}.gate_proj.weight" in ck:
            g, u, d = (ck.get(f"{b}{e}.{s}.weight") for s in SHARED_LINEARS)
        else:
            die(f"{b}{e}.gate_proj: neither fused, int4 nor .weight in the checkpoint")
        if g.shape[0] != I:
            die(f"{b}{e}.gate_proj has {g.shape[0]} rows, expected {I}")
        return _cast(torch.cat([g, u], 0), self.dtype), _cast(d, self.dtype)

    def fill(self, layer: int, ids) -> None:
        gate_up, down, have = self.buffers(layer)
        for e in ids:
            if e in have:
                continue
            have.add(e)
            gu, dn = self.expert(layer, e)
            gate_up[e], down[e] = to_device(gu, gate_up.device), to_device(dn, down.device)
            self.filled += 1

    def hook(self, layer: int):
        def fn(_mod, args):
            self.fill(layer, sorted(set(int(x) for x in args[1].reshape(-1).tolist())))
        return fn


# ------------------------------------------------------------------------------------------------
# PLE: the table read by mmap, and the hash restated in exact integers

def ple_hash_ids(tokens: torch.Tensor, multipliers, sizes, offsets, eos: int, ngram: int = 3,
                 heads_per_ngram: int = 8, prev: torch.Tensor | None = None,
                 mask: torch.Tensor | None = None) -> torch.Tensor:
    """The 16 n-gram row ids of each of `tokens` (int64 [T] -> [T, 16]), restated from M:1129-1189.

    History: token t's predecessor at distance s (1, 2) is used only if it exists and lies AFTER the last
    EOS strictly before t; otherwise it reads as EOS (M:1129-1143). `prev` are the ids before `tokens`
    (a cached decode passes them; transformers keeps the last 2, which is equivalent: an EOS further back
    can only hide predecessors that are themselves further back). `mask` [T] (0 = padding) maps padded
    ids to EOS first, as Qwen4ExpTextModel does (M:1471-1475). mixed = (t0 m0) XOR (t1 m1) [XOR (t2 m2)]
    in int64 (no overflow: m <= (2^63 - 1) // vocab), id = mixed mod prime_h + offset_h."""
    tokens = tokens.long()
    if mask is not None:
        tokens = torch.where(mask.bool(), tokens, torch.full_like(tokens, eos))
    seq = tokens if prev is None else torch.cat([prev.long(), tokens])
    n0 = seq.numel() - tokens.numel()
    pos = torch.arange(seq.numel())
    eos_pos = torch.where(seq == eos, pos, torch.full_like(pos, -1))
    last_incl = torch.cummax(eos_pos, 0).values
    last_before = torch.cat([torch.full((1,), -1, dtype=torch.long), last_incl[:-1]])
    shifted = []
    for s in range(ngram):
        src = pos - s
        ok = (src >= 0) & (src > last_before)
        shifted.append(torch.where(ok, seq[src.clamp_min(0)], torch.full_like(seq, eos)))
    m = torch.as_tensor(multipliers, dtype=torch.long)
    sizes = torch.as_tensor(sizes, dtype=torch.long)
    offsets = torch.as_tensor(offsets, dtype=torch.long)
    blocks = []
    for n in range(2, ngram + 1):
        a = (n - 2) * heads_per_ngram
        mixed = shifted[0] * m[0]
        for p in range(1, n):
            mixed = torch.bitwise_xor(mixed, shifted[p] * m[p])
        blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes[a:a + heads_per_ngram]) + offsets[a:a + heads_per_ngram])
    return torch.cat(blocks, -1)[n0:]


class PleTable:
    """16 rows a token by mmap. `source`: a snapshot directory whose PLE layer stores the table as
    `ngram_embedding.shard_K.weight` (bf16, or the tiny's fp32), or "int8:<dir>" - file:
    per head h `ple.h<h>.q` I8 [prime_h][160] and `ple.h<h>.s` F32 or BF16 [prime_h], an index json; a row
    dequantises to bf16(float(q) x float(s)) (row rule, the engine-format reference)."""

    def __init__(self, source: str, tc):
        if len(tc.ple_layer_ids) != 1:
            raise ValueError(f"one PLE layer expected, got ple_layer_ids {tc.ple_layer_ids}")
        d = tc.to_dict()
        self.sizes, self.offsets, self.total, self.padded = facts.head_table(d, 0)
        self.multipliers = facts.layer_multipliers(tc.vocab_size, tc.ngram_size, 0, tc.seed)
        self.eos = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else tc.eos_token_id
        self.heads = (tc.ngram_size - 1) * tc.heads_per_ngram
        self.ngram, self.heads_per_ngram = tc.ngram_size, tc.heads_per_ngram
        self.dim = tc.ple_embed_dim // self.heads
        self.reads = 0
        if source.startswith("int8:"):
            self.kind = "int8"
            ck = Ckpt(source[5:])
            self.q = [ck.mmap(f"ple.h{h}.q")[0] for h in range(self.heads)]
            self.s = [ck.mmap(f"ple.h{h}.s") for h in range(self.heads)]
            for h in range(self.heads):
                if self.q[h].shape != (self.sizes[h], self.dim):
                    raise ValueError(f"ple.h{h}.q is {self.q[h].shape}, expected ({self.sizes[h]}, {self.dim})")
            self.out_dtype = torch.bfloat16
        else:
            self.kind = "shards"
            ck = Ckpt(source)
            pre = lm_prefix(ck.keys())
            base = f"{pre}layers.{tc.ple_layer_ids[0] - 1}.ple.ple_embedding.ngram_embedding.shard_"
            parts = tc.split_ngram_parts
            self.shards = []
            for k in range(parts):
                arr, dt = ck.mmap(f"{base}{k}.weight")
                self.shards.append(arr)
            self.rows_per = self.padded // parts
            if any(a.shape != (self.rows_per, self.dim) for a in self.shards):
                raise ValueError(f"PLE shards are not {parts} x [{self.rows_per}, {self.dim}]")
            self.src_dtype = dt
            self.out_dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[dt]

    def ids(self, history: torch.Tensor, multipliers=None, sizes=None, offsets=None, prev=None, mask=None):
        """ple_hash_ids with this table's constants unless given (the checkpoint's I64 tensors)."""
        return ple_hash_ids(history, self.multipliers if multipliers is None else multipliers,
                            self.sizes if sizes is None else sizes, self.offsets if offsets is None else offsets,
                            self.eos, self.ngram, self.heads_per_ngram, prev=prev, mask=mask)

    def rows(self, ids: torch.Tensor) -> torch.Tensor:
        """int64 [..., 16] global row ids -> [..., 16, dim] (the shards' dtype, or bf16 from int8)."""
        flat = ids.reshape(-1, self.heads).long()
        out = torch.empty(flat.shape[0], self.heads, self.dim, dtype=self.out_dtype)
        self.reads += flat.numel()
        if self.kind == "shards":
            g = flat.reshape(-1).numpy()
            sh, lo = g // self.rows_per, g % self.rows_per
            res = np.empty((g.size, self.dim), dtype=self.shards[0].dtype)
            for k in np.unique(sh):
                sel = np.nonzero(sh == k)[0]
                res[sel] = self.shards[int(k)][lo[sel]]
            t = torch.from_numpy(res)
            if self.src_dtype == "BF16":
                t = t.view(torch.bfloat16)
            out.copy_(t.view(-1, self.heads, self.dim))
        else:
            for h in range(self.heads):
                local = (flat[:, h] - self.offsets[h]).numpy()
                if (local < 0).any() or (local >= self.sizes[h]).any():
                    raise ValueError(f"PLE head {h}: a row id outside [offset, offset + prime)")
                q = torch.from_numpy(np.asarray(self.q[h][local])).float()
                s_arr, s_dt = self.s[h]
                s = torch.from_numpy(np.asarray(s_arr[local]))
                s = s.view(torch.bfloat16).float() if s_dt == "BF16" else s.float()
                out[:, h] = (q * s.unsqueeze(-1)).to(torch.bfloat16)
        return out.view(*ids.shape, self.dim)


def ple_kind(ple: "PleTable | None") -> str:
    return ple.kind if ple is not None else "none"


def ple_table(source: str, tc) -> "PleTable | None":
    """The PLE table of a model with a PLE layer, else None (the dense Qwen4, a Qwen4-MoE config listing none)."""
    return PleTable(source, tc) if ple_layer_ids(tc) else None


class PleLookup(torch.nn.Module):
    """Stands in for `ngram_embedding` (nn.Embedding [320001536, 160]): rows from a PleTable, cast to
    the model's dtype. `weight` is a plain attribute (not a parameter), read by M:1192 for its device."""

    def __init__(self, table: PleTable, dtype: torch.dtype):
        super().__init__()
        self.table, self.dtype = table, dtype
        self.weight = torch.empty(0)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table.rows(ids.cpu()).to(device=ids.device, dtype=self.dtype)


# ------------------------------------------------------------------------------------------------
# the QSA indexer with cached compressed block keys

def _causal_visible(q_len: int, kv: int, device=None) -> torch.Tensor:
    past = kv - q_len
    return torch.arange(kv, device=device).unsqueeze(0) <= (torch.arange(q_len, device=device) + past).unsqueeze(1)


def block_keys(indexer, raw: torch.Tensor, starts_cos: torch.Tensor, starts_sin: torch.Tensor) -> torch.Tensor:
    """Complete blocks' compressed keys, M:757-766: raw [n*C, D] -> mean of C in fp32 -> raw dtype ->
    k_layernorm -> RoPE at each block's first position (cos / sin [n, rot] already gathered)."""
    m = mq()
    C, D = indexer.compress_ratio, indexer.index_head_dim
    groups = raw.view(-1, C, D)
    pooled = groups.float().mean(dim=1).to(raw.dtype)
    pooled = indexer.k_layernorm(pooled)
    return m.apply_rotary_pos_emb(pooled.unsqueeze(1), cos=starts_cos, sin=starts_sin).squeeze(1)


def cached_indexer_forward(self, hidden_states, position_embeddings, attention_mask, cache, **_kwargs):
    """The family's TextQSAIndexer.forward (5.26: it returns the selected KV indices [B][q][budget + C - 1], -1
    padded; the attention builds its mask from them) for batch 1 without padding (`attention_mask` is
    create_compression_mask's cumulative counts 0..kv), each complete block's compressed key computed once and kept
    beside the cache (`_q4_blocks`, the raw keys `_q4_raw` on the cache layer). The same selection as transformers'
    prepare_compression_groups / select_compression_indices: a block is the fp32 mean of C raw keys in the raw
    dtype, k_layernorm, RoPE at the block's first position; the top budget / C complete blocks by relu-summed
    scores, then the unfinished block's tokens. Optional per-instance attributes:
    `_q4_rec(layer_idx, pos, blocks, gap, scores)` records each row (scores: the fp32 block scores [n] of a row
    past the cut, else None); `_q4_force` (int32 [q][W] token lists)
    replaces the selection (the MTP head's skip_topk); `_q4_last` receives this call's token lists."""
    m = mq()
    B, q_len, _ = hidden_states.shape
    if B != 1:
        raise RuntimeError("the cached indexer is batch 1 (one sequence per item)")
    D, C = self.index_head_dim, self.compress_ratio
    top = self.token_budget // C
    cur_cos, cur_sin = position_embeddings   # 5.26: the current tokens' positions only
    qk = self.index_qk_proj(hidden_states)
    q, token_k = torch.split(qk, [self.index_n_heads * D, self.index_kv_heads * D], dim=-1)
    q, raw_keys = q.reshape(B, q_len, -1, D), token_k.reshape(B, q_len, -1, D).squeeze(2)
    q = self.q_layernorm(q)
    q = m.apply_rotary_pos_emb(q, cos=cur_cos, sin=cur_sin, unsqueeze_dim=2)
    store = cache.layers[self.layer_idx] if cache is not None else types.SimpleNamespace()
    prev = getattr(store, "_q4_raw", None)
    if prev is not None:   # a block's RoPE is at its first position, which may be an earlier call's
        raw_keys = torch.cat([prev, raw_keys], 1)
        cur_cos, cur_sin = torch.cat([store._q4_cos, cur_cos], 1), torch.cat([store._q4_sin, cur_sin], 1)
    store._q4_raw, store._q4_cos, store._q4_sin = raw_keys, cur_cos, cur_sin
    full_cos, full_sin = cur_cos, cur_sin
    counts = torch.atleast_2d(attention_mask)
    kv = counts.shape[-1] - 1
    past = kv - q_len
    dev = hidden_states.device
    if raw_keys.shape[1] != kv or not torch.equal(counts[0], torch.arange(kv + 1, device=counts.device)):
        raise RuntimeError("the cached indexer supports causal visibility only (no padding, no packing)")
    blocks = getattr(store, "_q4_blocks", None)
    have = 0 if blocks is None else blocks.shape[0]
    n_max = kv // C
    if n_max > have:
        starts = torch.arange(have, n_max, device=full_cos.device) * C
        new = block_keys(self, raw_keys[0, have * C:n_max * C], full_cos[0].index_select(0, starts),
                         full_sin[0].index_select(0, starts))
        blocks = new if blocks is None else torch.cat([blocks, new], 0)
        store._q4_blocks = blocks
    W = self.token_budget + C - 1
    selected = torch.full((B, q_len, W), -1, dtype=torch.int32, device=hidden_states.device)
    force = getattr(self, "_q4_force", None)
    rec = getattr(self, "_q4_rec", None)
    for r in range(q_len):
        p = past + r
        nvis = p + 1
        n = nvis // C
        if force is not None:
            row = force[r]
            selected[0, r, :] = row
            continue
        if n > 0:
            scores = torch.matmul(q[0, r].float(), blocks[:n].float().transpose(-1, -2)).transpose(-1, -2)
            scores = torch.relu(scores).sum(dim=-1) / math.sqrt(D)
            sel = scores.topk(min(top, n), dim=0).indices
            toks = torch.arange(n * C, device=dev).view(n, C).index_select(0, sel).flatten()
        else:
            sel = None
            toks = torch.tensor([], device=dev)
        tail = torch.arange(n * C, nvis, device=dev)
        toks = torch.cat([toks, tail]).to(torch.int32)
        selected[0, r, : toks.numel()] = toks
        if rec is not None:
            if n > top:
                v = scores.topk(top + 1, dim=0).values
                gap = float(v[-2] - v[-1])
                blk = sel.sort().values.to(torch.int32)
            else:
                gap, blk = math.inf, None
            rec(self.layer_idx, p, blk, gap, scores if blk is not None else None)
    self._q4_last = selected[0].clone()
    return selected


def patch_indexers(model_or_layers) -> list:
    """Replace every QSA indexer's forward with cached_indexer_forward; returns the indexers."""
    out = []
    for mod in model_or_layers.modules():
        if isinstance(mod, Q("TextQSAIndexer")):
            mod.forward = types.MethodType(cached_indexer_forward, mod)
            out.append(mod)
    return out


# ------------------------------------------------------------------------------------------------
# the streamed model

def build_streamed(snapshot: str, tc, ple: "PleTable | None" = None, keep_dense=(), keep_experts=(),
                   own_indexer: bool = False, expert_override=(), device=None, bf16_from: str | None = None,
                   bf16_groups: "dict[int, set[str]] | None" = None, hc8: bool = False):
    """The family's ForCausalLM on meta; embed / lm_head / final mixer resident; decoder layers streamed;
    routed experts lazy (MoE); the PLE table by mmap (a model with a PLE layer); QSA indexers cached (own_indexer: transformers' own
    per-query recomputation instead - hfcheck's other arm). Returns (model, prefetcher, lazy experts).
    device: where the weights are materialised and the forward runs (None: the CPU); the PLE rows are read on the
    host and moved.
    bf16_from / bf16_groups: an int4 export's linears of the named groups (BF16_GROUPS) in the named layers read from
    the bf16 original `bf16_from` instead (forced --bf16: which group's int4 error carries the logits' KL).
    hc8: the hyper-connection mixers' linears as the engine's int8 form (int8_sim.hc8_state; --hc int8, fp32 judges)."""
    ck = Ckpt(snapshot)
    src = Ckpt(bf16_from) if bf16_from else None
    bf16_groups = bf16_groups or {}
    pre = lm_prefix(ck.keys())
    with torch.device("meta"):
        model = Q("ForCausalLM")(tc)
    ple = ple or ple_table(snapshot, tc)
    for layer in model.model.layers:
        if getattr(layer, "ple", None) is not None:
            layer.ple.ple_embedding.ngram_embedding = PleLookup(ple, tc.dtype)
    if not own_indexer:
        patch_indexers(model)
    n = tc.num_hidden_layers
    per: dict[int, list[str]] = {i: [] for i in range(n)}
    rest = []
    for key in sorted(ck.keys()):
        if key.startswith(("mtp.", "model.visual.")):
            continue
        mm = re.match(re.escape(pre) + r"layers\.(\d+)\.", key)
        if mm:
            i = int(mm.group(1))
            if i >= n or ".mlp.experts." in key or ".ngram_embedding.shard_" in key:
                continue
            per[i].append(key)
        else:
            rest.append(key)
    checked: set = set()
    resident = layer_state(ck, rest, tc.dtype, checked, device)
    hc_form = _load("int8_sim").hc8_state if hc8 else (lambda sd: sd)
    resident = hc_form(resident)
    lazy = LazyExperts(ck, tc, pre + "layers.", keep_experts, override=expert_override, device=device,
                       bf16_from=src, bf16_layers=[i for i, g in bf16_groups.items() if "routed" in g],
                       qc=read_config(snapshot).get("quantization_config"))
    if lazy.override:
        print(f"routed experts of layers {sorted(lazy.override)} from --expert-override", flush=True)

    def layer_sd(i: int) -> dict[str, torch.Tensor]:
        swap = tuple(f"{pre}layers.{i}.{BF16_GROUPS[g]}" for g in bf16_groups.get(i, ()) if g != "routed")
        own = [k for k in per[i] if not (k.startswith(swap) and k.endswith(INT4))] if swap else per[i]
        sd = layer_state(ck, own, tc.dtype, checked, device)
        if swap:
            sd.update(layer_state(src, sorted({k.rsplit(".", 1)[0] + ".weight" for k in per[i] if k not in own}),
                                  tc.dtype, checked, device))
        lp = f"model.layers.{i}."
        bad = [k for k in sd if not k.startswith(lp)]
        if bad:
            raise RuntimeError(f"layer {i}: {bad[:3]} outside {lp}")
        out = hc_form({k[len(lp):]: v for k, v in sd.items()})
        if not getattr(tc, "q4_dense", 0):
            out["mlp.experts.gate_up_proj"], out["mlp.experts.down_proj"] = lazy.tensors(i)
        return out

    layers = list(model.model.layers)
    pf = _stream.attach(model, layers, layer_sd, resident,
                        rebuild=[(model.model, "rotary_emb", lambda: type(model.model.rotary_emb)(tc).to(device))],
                        keep=keep_dense)
    for i, layer in enumerate(layers):
        if not getattr(tc, "q4_dense", 0):
            layer.mlp.experts.register_forward_pre_hook(lazy.hook(i))
    model.q4_ple, model.q4_ckpt = ple, ck
    return model.eval(), pf, lazy


def hf_reference(snapshot: str, dtype: torch.dtype, num_layers: int | None = None, experts: str = DEFAULT_EXPERTS):
    """transformers' own from_pretrained model, un-streamed (the tiny / test sizes only)."""
    global FAMILY
    FAMILY = family_of(read_config(snapshot))
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(snapshot)
    if num_layers is not None:
        cfg.num_hidden_layers = num_layers
        cfg.layer_types = cfg.layer_types[:num_layers]
    model = Q("ForCausalLM").from_pretrained(snapshot, config=cfg, dtype=dtype, attn_implementation="eager")
    if FAMILY != "qwen4":   # the dense class takes no experts implementation
        model.config._experts_implementation = experts
    return model.eval()


# ------------------------------------------------------------------------------------------------
# the restated ops (the rounding chain the facts sheet pins; fixture imports these)

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float, group: int | None = None) -> torch.Tensor:
    """M:160-185: fp32, x * rsqrt(mean(x^2) + eps), times (1 + w) in fp32, ONE cast to x's dtype."""
    xf = x.float()
    if group is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group is not None:
        out = out.flatten(-2)
    return (out * (1.0 + w.float())).type_as(x)


def gated_residual(H: torch.Tensor, norm_w, down_w, up_w, inject_w, hc: int, hidden: int, eps: float):
    """M:1028-1045 restated: xn = grouped (1 + w) norm (group = hidden); g = sigmoid(up(silu(down(xn) / hc)))
    with a rounding after the linear, the division and each activation; mixed = mean_s(g * xn) (the
    product rounded, the mean in fp32 rounded once); inj = 2 * sigmoid(inject(xn) / hc). Returns mixed,
    or (mixed, H, inj) with the inject rows."""
    xn = rms_norm(H, norm_w, eps, group=hidden)
    g = F.silu(F.linear(xn, down_w) / hc)
    g = torch.sigmoid(F.linear(g, up_w))
    mixed = (g.unflatten(-1, (hc, hidden)) * xn.unflatten(-1, (hc, hidden))).mean(dim=-2)
    if inject_w is None:
        return mixed
    return mixed, H, 2 * torch.sigmoid(F.linear(xn, inject_w) / hc)


def hc_combine(H0: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
    """M:1315-1322: H0 + y (x) inj - the product rounded to the dtype, then the add."""
    return H0 + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


def gdn_gated_norm(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float, act: str = "sigmoid"):
    """M:195-204: x-hat in fp32, cast to x's dtype, times w in that dtype (rounded), times act(z) in fp32,
    one cast. act = config.output_gate_type (sigmoid for this model, M:518)."""
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = w * xf.to(dt)
    y = y * (torch.sigmoid(z.float()) if act == "sigmoid" else F.silu(z.float()))
    return y.to(dt)


def router(x: torch.Tensor, w: torch.Tensor, k: int, norm_topk: bool = True):
    """M:983-992: logits = x W^T (dtype), softmax over E in fp32, topk, renormalised in fp32, cast."""
    logits = F.linear(x, w)
    p = F.softmax(logits, dtype=torch.float, dim=-1)
    v, i = torch.topk(p, k, dim=-1)
    if norm_topk:
        v = v / v.sum(dim=-1, keepdim=True)
    return logits, v.to(logits.dtype), i


# ------------------------------------------------------------------------------------------------
# recording

class Recorder:
    """Per layer and row (golden layout, module docstring); `act_from` = the first absolute position whose
    activations are kept (a dict: per key). Rows are bucketed by `key` (layer_major's item) - 0 for a sequential
    run. Everything recorded is kept on the host."""

    def __init__(self, model, tc, act_from: int = 0, acts: bool = True, want_p: bool = False,
                 want_scores: bool = False):
        self.tc, self.k, self.n = tc, tc.num_experts_per_tok, tc.num_hidden_layers
        self.act_from, self.acts, self.want_p, self.want_scores = act_from, acts, want_p, want_scores
        self.key = 0
        self.base: dict = {}             # key -> the absolute position of the current forward's row 0
        self.rows: dict = {}
        self.qsa: dict = {}
        self.hooks = []
        self.indexers = []
        for i, layer in enumerate(model.model.layers):
            mixer = layer.linear_attn if tc.layer_types[i] == "linear_attention" else layer.self_attn
            if acts:
                self.hooks += [layer.register_forward_hook(self._act(f"H.L{i}")),
                               mixer.register_forward_hook(self._act(f"mixer.L{i}")),
                               layer.mlp.register_forward_hook(self._act(f"moe.L{i}"))]
            if hasattr(layer.mlp, "gate"):   # a dense model's MLP has no router
                self.hooks.append(layer.mlp.gate.register_forward_hook(self._router(i)))
            if getattr(layer, "ple", None) is not None:
                self.hooks.append(layer.ple.ple_embedding.ngram_embedding.register_forward_hook(
                    lambda _m, a, _o: self._put("ple.ids", a[0].detach().reshape(-1, a[0].shape[-1]).clone())))
            if tc.layer_types[i] != "linear_attention":
                layer.self_attn.indexer._q4_rec = self._qsa
                self.indexers.append(layer.self_attn.indexer)

    def remove(self):
        for h in self.hooks:
            h.remove()
        for ix in self.indexers:
            if getattr(ix, "_q4_rec", None) == self._qsa:
                ix._q4_rec = None

    def _bucket(self):
        return self.rows.setdefault(self.key, {})

    def _put(self, name, t):
        self._bucket().setdefault(name, []).append(t.cpu())

    def _act(self, name):
        def fn(_m, _a, out):
            t = out[0] if isinstance(out, tuple) else out
            t = t.detach()[0]
            act_from = self.act_from[self.key] if isinstance(self.act_from, dict) else self.act_from
            skip = max(0, act_from - self.base.get(self.key, 0))
            if skip < t.shape[0]:
                self._put(name, t[skip:].to(torch.bfloat16).clone())
        return fn

    def _router(self, i):
        def fn(_m, _a, out):
            logits, scores, idx = out
            full = F.softmax(logits.detach(), dtype=torch.float, dim=-1)          # M:986
            p = full.sort(-1, descending=True).values
            self._put(f"route.ids.L{i}", idx.detach().to(torch.int32).clone())
            self._put(f"route.w.L{i}", scores.detach().float().clone())
            self._put(f"route.gap.L{i}", (p[:, self.k - 1] - p[:, self.k]).clone())
            if self.want_scores:                                                   # the gates' score judge
                top = full.topk(min(ROUTE_TOP, full.shape[-1]), dim=-1)
                self._put(f"route.top.ids.L{i}", top.indices.to(torch.int32).clone())
                self._put(f"route.top.p.L{i}", top.values.clone())
                self._put(f"route.top.logit.L{i}", logits.detach().float().gather(-1, top.indices).clone())
            if self.want_p:                                                        # M:987-989 before the cast
                top = full.gather(-1, idx.detach())
                if self.tc.norm_topk_prob:
                    top /= top.sum(dim=-1, keepdim=True)
                self._put(f"route.p.L{i}", top.clone())
        return fn

    def _qsa(self, layer, pos, blocks, gap, scores=None):
        b = self.qsa.setdefault(self.key, {}).setdefault(layer, {"pos": [], "gap": [], "sel": [], "score": []})
        b["pos"].append(pos)
        b["gap"].append(gap)
        if blocks is not None:
            row = torch.full((self.tc.indexer_budget // self.tc.indexer_compress_ratio,), -1, dtype=torch.int32)
            row[: blocks.numel()] = blocks
            b["sel"].append((pos, row))
            if self.want_scores and scores is not None:
                b["score"].append((pos, scores.detach().float().cpu()))

    def tensors(self, key=0) -> dict[str, torch.Tensor]:
        out = {k: torch.cat(v, 0).contiguous() for k, v in self.rows.get(key, {}).items()}
        for layer, b in self.qsa.get(key, {}).items():
            order = sorted(range(len(b["pos"])), key=lambda j: b["pos"][j])
            out[f"qsa.gap.L{layer}"] = torch.tensor([b["gap"][j] for j in order], dtype=torch.float32)
            sel = sorted(b["sel"], key=lambda x: x[0])
            W = self.tc.indexer_budget // self.tc.indexer_compress_ratio
            out[f"qsa.sel.L{layer}"] = (torch.stack([r for _, r in sel]) if sel
                                        else torch.empty(0, W, dtype=torch.int32))
            if self.want_scores and sel:   # the rows of qsa.sel, each row's n = (p + 1) // 4 scores, -1 past them
                sc = sorted(b["score"], key=lambda x: x[0])
                if [q for q, _ in sc] != [q for q, _ in sel]:
                    raise RuntimeError(f"QSA layer {layer}: the score rows are not the selection rows")
                S = torch.full((len(sc), max(r.numel() for _, r in sc)), -1.0, dtype=torch.float32)
                for j, (_, r) in enumerate(sc):
                    S[j, : r.numel()] = r
                out[f"qsa.score.L{layer}"] = S
        return out


def gap_line(g: torch.Tensor, what: str) -> str:
    g = g[torch.isfinite(g)].double()
    if g.numel() == 0:
        return f"{what}: no rows past the cut"
    qs = torch.quantile(g, torch.tensor([0.0, 0.0001, 0.001, 0.01, 0.5], dtype=torch.float64)).tolist()
    return (f"{what} over {g.numel()} (row, layer): ==0 {int((g == 0).sum())}, <1e-4 {int((g < 1e-4).sum())}, "
            f"<1e-3 {int((g < 1e-3).sum())}; min/p0.01%/p0.1%/p1%/median " + " / ".join(f"{x:.3g}" for x in qs))


def gap_summary(t: dict, tc) -> list[str]:
    n = tc.num_hidden_layers
    lines = [] if getattr(tc, "q4_dense", 0) else [
        gap_line(torch.cat([t[f"route.gap.L{i}"] for i in range(n)]),
                 f"MoE {tc.num_experts_per_tok}th/{tc.num_experts_per_tok + 1}th gap")]
    q = [i for i in range(n) if tc.layer_types[i] != "linear_attention" and f"qsa.gap.L{i}" in t]
    if q:
        lines.append(gap_line(torch.cat([t[f"qsa.gap.L{i}"] for i in q]), "QSA 512th/513th gap (all QSA layers)"))
        for i in q:
            lines.append("  " + gap_line(t[f"qsa.gap.L{i}"], f"QSA 512th/513th gap L{i}"))
    return lines


# ------------------------------------------------------------------------------------------------
# layer-major batches (oracle_generate --batch's shape; trace's engine)

LAYER_MAJOR_TRANSFORMERS = PINNED_TRANSFORMERS   # the version layer_major's prologue was checked against


def layer_major(model, pf, rec: "Recorder | None" = None, tap=None):
    """-> step_many(items) for build_streamed's model: items = [(ids, pos, state)], state a dict whose
    "cache" is None before the first chunk. Returns per item the pre-mixer 4-stream hidden [T, hc*H]
    (the last layer's materialised output) - logits via `final_logits`. BITWISE what
    `model(input_ids=[ids], cache=cache, use_cache=True)` computes: Qwen4ExpTextModel.forward's
    prologue (5.24: M:1417-1479) restated with the module's own functions, each decoder layer called with the
    arguments its loop passes (M:1481-1492). Layer-major: every item through layer 0, then layer 1, ...
    with stream.py's hold mode, so one pass reads each layer's weights once for all items. `rec.key` (and
    `tap.key`) is set to the item's key - keys[j], default j - before each of its calls."""
    m = mq()
    tm = model.model
    cfg = tm.config
    layers = list(tm.layers[: cfg.num_hidden_layers])
    eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id

    def prologue(ids, pos, st):
        x = torch.tensor([list(ids)], device=tm.embed_tokens.weight.device)
        h = tm.embed_tokens(x)
        ple_ids = x if ple_layer_ids(cfg) else None
        if st.get("cache") is None:
            st["cache"] = m.DynamicCache(config=cfg)
        cache = st["cache"]
        past = cache.get_seq_length()
        if past != pos:
            raise RuntimeError(f"position {pos} fed to a cache of {past} tokens")
        position_ids = torch.arange(h.shape[1], device=h.device) + past
        position_ids = position_ids.view(1, 1, -1).expand(4, h.shape[0], -1)[1:]
        mk = {"config": cfg, "inputs_embeds": h, "attention_mask": None, "cache": cache}
        masks = {"indexed_attention": m.create_compression_mask(**mk),
                 "linear_attention": m.create_recurrent_attention_mask(**mk)}
        conv_mask = masks.get("linear_attention")
        if ple_layer_ids(cfg) and conv_mask is not None:
            ple_ids = torch.where(conv_mask.bool(), ple_ids, eos)
        pe = tm.rotary_emb(h, position_ids)
        return {"h": h.repeat(1, 1, cfg.hc_count), "pe": pe, "masks": masks, "conv": conv_mask,
                "ple": ple_ids, "cache": cache, "past": past}

    def select(key, past):
        if rec is not None:
            rec.key = key
            rec.base[key] = past
        if tap is not None:
            tap.key = key

    @torch.no_grad()
    def step_many(items, keys=None):
        import transformers
        if not transformers.__version__.startswith(LAYER_MAJOR_TRANSFORMERS):
            raise RuntimeError(f"layer_major restates transformers {LAYER_MAJOR_TRANSFORMERS}x's Qwen4ExpTextModel."
                               f"forward; this is {transformers.__version__}")
        keys = list(range(len(items))) if keys is None else list(keys)
        ps = []
        for j, (ids, pos, st) in enumerate(items):
            select(keys[j], pos)
            ps.append(prologue(ids, pos, st))
        pf.hold = True
        try:
            for layer in layers:
                for j, p in enumerate(ps):
                    select(keys[j], p["past"])
                    kw = {} if FAMILY == "qwen4" else {"ple_input_ids": p["ple"]}   # the dense layer takes none
                    p["h"] = layer(p["h"], position_embeddings=p["pe"], attention_mask=p["masks"]["indexed_attention"],
                                   conv_mask=p["conv"], cache=p["cache"], **kw)
                pf.release()
        finally:
            pf.hold = False
            pf.release()
        out = []
        for p in ps:
            out.append(p["h"][0])
            p.clear()
        return out
    return step_many


@torch.no_grad()
def final_logits(model, R: torch.Tensor) -> torch.Tensor:
    """The final mixer (no inject) and lm_head over pre-mixer rows R [T, hc*H] (M:1492, M:1665)."""
    return model.lm_head(model.model.hyper_connection_mixer(R[None]))[0]


# ------------------------------------------------------------------------------------------------
# a sequential run (prompt in chunks, then greedy decode)

def read_ids(path: str) -> list[int]:
    return [int(x) for x in open(path, encoding="utf-8").read().split()]


@torch.no_grad()
def forward_chunks(model, ids: list[int], chunk: int, cache=None, rec: "Recorder | None" = None,
                   on_logits=None, logits_to_keep: int = 0, route_replay=None, pos0: int | None = None,
                   after_chunk=None, embeds: "torch.Tensor | None" = None, positions: "torch.Tensor | None" = None):
    """model(input_ids=chunk, cache=cache) over `ids` in chunks (whole when chunk <= 0): the
    reference's prefill. on_logits(row0, logits bf16 [c][V]) sees every chunk's logits. Returns the cache.
    pos0: the absolute position of ids[0] when it is not the cache's length (a run resumed from a checkpoint);
    after_chunk(cache, next position) runs after each chunk.
    embeds [1][len(ids)][H] / positions [3][1][len(ids)]: an image prompt's input rows (the image features in place
    of the pads' embeddings) and its M-RoPE positions; `ids` are then the n-gram ids, the pads included."""
    pos = pos0 if pos0 is not None else 0 if cache is None else cache.get_seq_length()
    if not ids:   # a run resumed from a checkpoint taken after the prompt's last id
        return cache
    c = chunk if chunk > 0 else len(ids)
    for a in range(0, len(ids), c):
        part = ids[a:a + c]
        if rec is not None:
            rec.base[rec.key] = pos + a
        if route_replay is not None:
            route_replay.row0 = pos + a
        dev = model.model.embed_tokens.weight.device
        feed = ({"input_ids": torch.tensor([part], device=dev)} if embeds is None else
                {"inputs_embeds": embeds[:, a:a + c], "position_ids": positions[:, :, a:a + c],
                 "ple_input_ids": torch.tensor([part], device=dev)})
        out = model(**feed, cache=cache, use_cache=True, logits_to_keep=logits_to_keep)
        cache = out.cache
        if on_logits is not None:
            on_logits(pos + a + len(part) - out.logits.shape[1], out.logits[0])
        if after_chunk is not None:
            after_chunk(cache, pos + a + len(part))
    return cache


def auto_chunk(n: int, chunk: int) -> int:
    if chunk >= 0:
        return chunk
    return 0 if n <= 4096 else 2048


class StateDump:
    """Prompt-boundary state in engine order; floats stay f32, rings use absolute position modulo capacity.

    HF retains only the PLE convolution's live history. Capture norm_conv's rows to preserve the engine's
    entire ring; GDN's dead conv slots are zero, as in qwen4exp_prefill_test's snap().
    """

    def __init__(self, model):
        self.ple = {}
        self.hooks = []
        for i, layer in enumerate(model.model.layers):
            if getattr(layer, "ple", None) is not None:
                def capture(_m, _a, out, i=i):
                    old = self.ple.get(i)
                    rows = out.detach()[0].float()
                    self.ple[i] = (rows if old is None else torch.cat([old, rows]))[-16:].clone()
                self.hooks.append(layer.ple.norm_conv.register_forward_hook(capture))

    def tensors(self, cache, tc, ids):
        n = len(ids)
        out = {"prompt.ids": torch.tensor(ids, dtype=torch.int32)}

        def ring(rows, size):
            r = torch.zeros((size, *rows.shape[1:]), dtype=rows.dtype)
            start = n - rows.shape[0]
            for j, row in enumerate(rows):
                r[(start + j) % size] = row
            return r.contiguous()

        for i, layer in enumerate(cache.layers):
            b = f"state.L{i}."
            if tc.layer_types[i] == "linear_attention":
                out[b + "gdn"] = layer.recurrent_states[0][0].float().clone().contiguous()
                live = layer.conv_states[0][0, :, -min(n, 3):].t().float()
                out[b + "conv"] = ring(live, 32)   # the engine's GDN conv ring (qwen4exp_sizes.h kConvRing)
            else:
                out[b + "k"] = layer.keys[0].transpose(0, 1).flatten(1).float().contiguous()
                out[b + "v"] = layer.values[0].transpose(0, 1).flatten(1).float().contiguous()
                out[b + "ckeys"] = layer._q4_blocks.float().clone().contiguous()
                out[b + "tail"] = ring(layer._q4_raw[0, -min(n, 8):].float(), 8)
            if i in self.ple:
                out[b + "ple"] = ring(self.ple[i], 16)
                out[b + "ple_ids"] = ring(torch.tensor(ids[-16:], dtype=torch.int32), 16)
        for h in self.hooks:
            h.remove()
        return {k: v.cpu() for k, v in out.items()}


def cmd_run(a) -> None:
    from safetensors.torch import save_file
    if a.device != "cpu" and a.dtype != "fp32":
        # device.py pins and checks fp32 only; a card's bf16 GEMMs round unlike cpu_bf16.py's fp32-accumulated ones
        die("run --device: fp32 only (a bf16 reference runs on the CPU)")
    dev_mod = _load("device")
    dev = dev_mod.setup(a.device)
    t0 = time.time()
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, transformers {transformers_version()}, intra-op threads {torch.get_num_threads()} "
          f"(OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')})")
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    tc = text_config(a.snapshot, a.layers, a.experts, dtype=dtype)
    require_cacheable(tc)
    if (a.lm_head == "int8" or a.hc == "int8") and dtype != torch.float32:
        die("--lm-head int8 / --hc int8 are quantisation-aware fp32 judges: use --dtype fp32")
    used = a.vocab_used if a.vocab_used is not None else min(248077, tc.vocab_size) if a.state_dump else tc.vocab_size
    if not 1 <= used <= tc.vocab_size:
        die(f"--vocab-used {used}: expected 1..{tc.vocab_size}")
    ids = read_ids(a.prompt)
    if a.cycle:
        if not ids or a.cycle < 1:
            die("--cycle needs a nonempty prompt and a positive length")
        ids = [ids[i % len(ids)] for i in range(a.cycle)]
    T = len(ids)
    if not 1 <= T <= a.max_prompt:
        die(f"{a.prompt}: {T} ids (1..{a.max_prompt})")
    ple = ple_table(ple_source(a.snapshot, a.ple), tc)
    replay, force = None, None
    if getattr(a, "force", None):
        if getattr(a, "engine_routes", None):
            die("--force and --engine-routes both force the continuation: give one")
        force = read_ids(a.force)
        if len(force) < a.gen:
            die(f"--force {a.force}: {len(force)} ids, --gen {a.gen}")
        force = force[: a.gen]
    if getattr(a, "engine_routes", None):
        from safetensors.torch import load_file
        if dtype != torch.float32 or not a.state_dump:
            die("--engine-routes requires --dtype fp32 --state-dump")
        trace = load_file(a.engine_routes)
        route_module = _load("qwen4exp_routes")
        route_module.validate_trace(trace, tc.num_hidden_layers, T, a.gen, a.lm_head == "int8",
                                    ple_kind(ple) == "int8", used, tc.vocab_size)
        if trace["prompt.ids"].tolist() != ids or trace["tokens"].numel() != a.gen:
            die("engine route trace prompt / forced continuation mismatch")
        force = trace["tokens"].tolist()
        replay = route_module.RouteReplay(trace, tc.num_hidden_layers, tc.num_experts_per_tok,
                                                    tc.norm_topk_prob)
    model, pf, lazy = build_streamed(a.snapshot, tc, ple, expert_override=a.expert_override, device=dev,
                                     hc8=a.hc == "int8")
    if a.lm_head == "int8":
        with torch.no_grad():
            model.lm_head.weight = torch.nn.Parameter(
                _load("int8_sim").int8_head_weight(model.lm_head.weight.cpu()).to(dev), requires_grad=False)
    if replay is not None:
        replay.attach(model)   # Recorder must see the judged, possibly aligned route, not the original top-k.
    chunk = auto_chunk(T, a.chunk)
    act_from = max(0, T - a.act_tail) if a.act_tail >= 0 else 0
    log_from = max(0, T - max(1, a.logits_tail)) if a.logits_tail >= 0 else 0   # the last prompt row: greedy
    print(f"config: {tc.num_hidden_layers} layers ({sum(t != 'linear_attention' for t in tc.layer_types)} QSA), "
          f"{tc.num_experts} experts top-{tc.num_experts_per_tok}, hidden {tc.hidden_size} x {tc.hc_count} streams, "
          f"attn eager, experts {tc._experts_implementation}; PLE {ple_kind(ple)}; prompt {T} ids, chunk {chunk or 'whole'}; "
          f"activations from row {act_from}, logits from row {log_from}; built {time.time() - t0:.1f}s", flush=True)
    rec = Recorder(model, tc, act_from=act_from, acts=not a.state_dump, want_scores=True)
    state_dump = StateDump(model) if a.state_dump else None
    rows, nll = [], torch.empty(max(T - 1, 0))
    ids_t = torch.tensor(ids)

    def on_logits(r0, lg):
        for b0 in range(0, lg.shape[0], 256):             # 256 rows at a time: a 2048-row f32 block is 2 GB
            lf = lg[b0:b0 + 256].float().cpu()
            ra = r0 + b0
            r1 = ra + lf.shape[0]
            a_, b_ = ra, min(r1, T - 1)
            if b_ > a_:
                nll[a_:b_] = -torch.log_softmax(lf[: b_ - a_], -1).gather(-1, ids_t[a_ + 1:b_ + 1, None])[:, 0]
            if r1 > log_from:
                rows.append(lf[max(0, log_from - ra):].clone())
    # <out>.ckpt: the cache, the recorder and the rows so far, written after each prompt chunk (write, then rename); a run
    # with the same arguments continues from it, and it is deleted when the golden is saved
    ckpt = a.out + ".ckpt"
    ident = {"snapshot": os.path.abspath(a.snapshot), "ids": ids, "chunk": chunk, "dtype": a.dtype, "layers": a.layers,
             "experts": a.experts, "ple": ple_kind(ple), "lm_head": a.lm_head, "used": used, "gen": a.gen, "force": force,
             "state_dump": bool(a.state_dump), "act_from": act_from, "log_from": log_from,
             "engine_routes": os.path.abspath(a.engine_routes) if replay is not None else None}
    if dev.type != "cpu":   # a checkpoint holds the cache on its own device: never resumed on another
        ident["device"] = dev.type
    cache, resume = None, 0
    if os.path.exists(ckpt):
        saved = torch.load(ckpt, weights_only=False)
        if saved["ident"] == ident:
            cache, resume = saved["cache"], saved["next"]
            rec.rows, rec.qsa = saved["rec_rows"], saved["rec_qsa"]
            rows[:] = saved["rows"]
            nll.copy_(saved["nll"])
            if state_dump is not None:
                state_dump.ple.update(saved["ple"])
            if replay is not None:
                replay.bad = saved["bad"]
            print(f"Resuming from {os.path.basename(ckpt)}: {resume} of {T} prompt tokens done", flush=True)
        del saved

    def save_ckpt(cache, nxt):
        torch.save({"ident": ident, "cache": cache, "next": nxt, "rec_rows": rec.rows, "rec_qsa": rec.qsa,
                    "rows": rows, "nll": nll, "ple": state_dump.ple if state_dump is not None else {},
                    "bad": replay.bad if replay is not None else 0}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
    t1 = time.time()
    cache = forward_chunks(model, ids[resume:], chunk, cache=cache, rec=rec, on_logits=on_logits, route_replay=replay,
                           pos0=resume, after_chunk=save_ckpt)
    state = state_dump.tensors(cache, tc, ids) if state_dump else {}
    print(f"prompt forward {time.time() - t1:.1f}s ({lazy.filled} expert dequants, {ple.reads if ple else 0} PLE rows)", flush=True)
    tokens: list[int] = []
    t2 = time.time()
    last = rows[-1][-1]
    for step in range(a.gen):
        nxt = force[step] if force is not None else int(torch.argmax(last[:used]).item())
        tokens.append(nxt)
        rec.base[0] = T + step
        if replay is not None:
            replay.row0 = T + step
        with torch.no_grad():
            out = model(input_ids=torch.tensor([[nxt]], device=dev), cache=cache, use_cache=True)
        cache = out.cache
        rows.append(out.logits[0].float().cpu())
        last = rows[-1][-1]
        if step == 0:
            print(f"  first decode step {time.time() - t2:.1f}s", flush=True)
    print(f"greedy {a.gen}: {time.time() - t2:.1f}s -> {tokens}", flush=True)
    rec.remove()
    t = rec.tensors()
    t["logits"] = torch.cat(rows, 0).contiguous()
    t["tokens"] = torch.tensor(tokens, dtype=torch.int32)
    t["nll"] = nll.float().contiguous()
    if replay is not None:
        replay.remove()
        t.update(replay.tensors())
        t["engine.trace.spec"] = trace["trace.spec"].clone()
        t["engine.trace.path"] = trace["trace.path"].clone()
        for l in range(tc.num_hidden_layers):
            t[f"engine.route.ids.L{l}"] = trace[f"route.ids.L{l}"].to(torch.int32)
        print(f"f32 route judge: {replay.bad} rejected engine choices; only accepted near-ties replayed", flush=True)
    n_rows = T + a.gen
    routed = not getattr(tc, "q4_dense", 0)   # a dense model has no router outputs
    for i in range(tc.num_hidden_layers if routed else 0):
        for k in ("route.ids", "route.w", "route.gap"):
            if t[f"{k}.L{i}"].shape[0] != n_rows:
                die(f"{k}.L{i} has {t[f'{k}.L{i}'].shape[0]} rows, expected {n_rows}")
    if "ple.ids" in t and t["ple.ids"].shape[0] != n_rows:
        die(f"ple.ids has {t['ple.ids'].shape[0]} rows, expected {n_rows}")
    if not a.state_dump and not torch.isfinite(t[f"H.L{tc.num_hidden_layers - 1}"].float()).all():
        die("the last layer's output has NaN/Inf - the weights are wrong")
    for line in gap_summary(t, tc):
        print(line)
    row0 = ((T - 1) // (chunk or T)) * (chunk or T)
    if a.state_dump:
        # Keep only the final prompt chunk's decisions; generation logits are teacher-forced on tokens below.
        for i in range(tc.num_hidden_layers):
            for k in (("route.ids", "route.w", "route.gap", "route.top.ids", "route.top.p", "route.top.logit")
                      if routed else ()):
                name = f"{k}.L{i}"
                t[name] = t[name][row0:T].clone()
            name = f"qsa.sel.L{i}"
            if name in t:
                first = max(0, tc.indexer_budget + tc.indexer_compress_ratio - 1)
                for k in ("qsa.sel", "qsa.score"):
                    key = f"{k}.L{i}"
                    if key in t:
                        t[key] = t[key][max(0, row0 - first):max(0, T - first)].clone()
                t[f"qsa.gap.L{i}"] = t[f"qsa.gap.L{i}"][row0:T].clone()
        t["logits"] = t["logits"][T - 1 - log_from:].clone()
        if "ple.ids" in t:
            t["ple.ids"] = t["ple.ids"][row0:T].clone()
        t["state.spec"] = torch.tensor([3 if replay else 1, int(dtype == torch.float32), tc.num_hidden_layers, T, row0, a.gen,
                                       int(a.lm_head == "int8"), int(ple_kind(ple) == "int8"), used],
                                       dtype=torch.int32)
        t.update(state)
        log_from = T - 1
    meta = {"snapshot": os.path.abspath(a.snapshot), "prompt": os.path.abspath(a.prompt), "n_prompt": str(T),
            "gen": str(a.gen), "layers": str(tc.num_hidden_layers), "chunk": str(chunk), "ple": ple_kind(ple),
            "force": os.path.abspath(a.force) if getattr(a, "force", None) else "",
            "dtype": a.dtype, "state_format": ("qwen4exp-prefill-aligned-staging-v3" if replay else
                                                "qwen4exp-prefill-v1") if a.state_dump else "",
            "lm_head": a.lm_head, "vocab_used": str(used),
            "route_replay": "f32-bf16-ulp" if replay else "", "route_rejects": str(replay.bad if replay else 0),
            "route_row0": str(row0),
            "act_row0": str(act_from), "logits_row0": str(log_from), "qsa_row0": str(QSA_DENSE_ROWS),
            "attn_implementation": "eager", "experts_implementation": tc._experts_implementation,
            "transformers": transformers_version(), "torch": torch.__version__, "device": dev_mod.describe(dev),
            "ppl": f"{math.exp(float(nll.double().mean())) if T > 1 else float('nan'):.6g}",
            "model": f"{FAMILY} ({FAMILIES[FAMILY]}ForCausalLM, tools/oracle/qwen4exp_ref.py, layer-streamed)"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_file(t, a.out, metadata=meta)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"wrote {a.out}: {len(t)} tensors; prompt ppl {meta['ppl']}")
    peak = f", device peak {torch.xpu.max_memory_allocated(dev) / 2**30:.1f} GiB" if dev.type == "xpu" else ""
    print(f"wall {time.time() - t0:.1f}s, peak RSS {rss:.1f} GiB{peak}, prefetch wait {pf.seconds:.1f}s")


def attention_in_row_groups(rows: int):
    """transformers' eager attention with its query rows taken `rows` at a time: each row's scores, softmax and
    output are the same ops over the same keys, but the [heads][q][kv] weights never exceed `rows` rows (at 131k
    positions a 1024-row chunk's are 8.6 GB a tensor and run the card out of memory past ~61k)."""
    m = mq()

    def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        k = m.repeat_kv(key, module.num_key_value_groups).transpose(2, 3)
        v = m.repeat_kv(value, module.num_key_value_groups)
        out = []
        for r in range(0, query.shape[2], rows):
            w = torch.matmul(query[:, :, r:r + rows], k) * scaling
            if attention_mask is not None:
                w = w + (attention_mask[:, :, r:r + rows] if attention_mask.shape[2] > 1 else attention_mask)
            w = F.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            out.append(torch.matmul(w, v))
        return torch.cat(out, 2).transpose(1, 2).contiguous(), None
    return attn


def cmd_forced(a) -> None:
    """Every forced context <k>.prompt.ids + <k>.force.ids of --dir without <k>.golden.safetensors in --out, in ONE
    layer-major pass (layer_major: each layer's weights are read and materialised once for all the contexts; a
    sequence past --chunk's whole-pass limit takes one pass per chunk). The continuation is teacher-forced inside the
    pass - prompt + force[:gen] is one sequence - so row T - 1 + j is the decision of force[j], as `run --force`'s
    decode step j computes it one id at a time (the same ops; GDN's chunked rule instead of its recurrent one on
    those rows, an fp32 summation order). The golden is `run --force --act-tail 0 --logits-tail 1`'s layout."""
    from safetensors.torch import save_file
    dev_mod = _load("device")
    dev = dev_mod.setup(a.device)
    t0 = time.time()
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, transformers {transformers_version()}, intra-op threads {torch.get_num_threads()}")
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    tc = text_config(a.snapshot, a.layers, a.experts, dtype=dtype)
    require_cacheable(tc)
    if (a.lm_head == "int8" or a.hc == "int8") and dtype != torch.float32:
        die("--lm-head int8 / --hc int8 are quantisation-aware fp32 judges: use --dtype fp32")
    jobs = []
    for pf_ in sorted(f for f in os.listdir(a.dir) if f.endswith(".prompt.ids")):
        k = pf_[: -len(".prompt.ids")]
        if os.path.exists(os.path.join(a.out, f"{k}.golden.safetensors")):
            print(f"{k}: kept")
            continue
        ids, force = read_ids(os.path.join(a.dir, pf_)), read_ids(os.path.join(a.dir, f"{k}.force.ids"))
        if not ids or not force or len(ids) + len(force) > a.max_prompt:
            die(f"{k}: {len(ids)} prompt + {len(force)} forced ids (1..{a.max_prompt} in all)")
        jobs.append((k, ids, force))
    if not jobs:
        print("nothing to do")
        return
    ple = PleTable(ple_source(a.snapshot, a.ple), tc)
    groups: dict[int, set[str]] = {}
    for spec in a.bf16:
        g, _, r = spec.partition(":")
        lo, _, hi = (r or f"0-{tc.num_hidden_layers - 1}").partition("-")
        for g1 in (BF16_GROUPS if g == "all" else [g]):
            if g1 not in BF16_GROUPS:
                die(f"--bf16 {spec}: groups are {', '.join(BF16_GROUPS)}, all")
            for i in range(int(lo), int(hi or lo) + 1):
                groups.setdefault(i, set()).add(g1)
    if groups and not a.bf16_from:
        die("--bf16 needs --bf16-from <the bf16 original>")
    if groups:
        print(f"bf16 from the original: {' '.join(a.bf16)}")
    model, pf, lazy = build_streamed(a.snapshot, tc, ple, expert_override=a.expert_override, device=dev,
                                     bf16_from=a.bf16_from, bf16_groups=groups, hc8=a.hc == "int8")
    if a.attn_rows:
        mq().eager_attention_forward = attention_in_row_groups(a.attn_rows)
    if a.lm_head == "int8":
        with torch.no_grad():
            model.lm_head.weight = torch.nn.Parameter(
                _load("int8_sim").int8_head_weight(model.lm_head.weight.cpu()).to(dev), requires_grad=False)
    seqs = {k: ids + force for k, ids, force in jobs}
    T = {k: len(ids) for k, ids, _ in jobs}
    chunk = {k: auto_chunk(len(q), a.chunk) or len(q) for k, q in seqs.items()}
    rec = Recorder(model, tc, act_from=dict(T), want_scores=not a.no_scores)
    step_many = layer_major(model, pf, rec)
    state = {k: {} for k in seqs}
    rows = {k: [] for k in seqs}
    nll = {k: torch.empty(T[k] - 1) for k in seqs}
    print(f"config: {tc.num_hidden_layers} layers, {tc.num_experts} experts top-{tc.num_experts_per_tok}, attn eager, "
          f"experts {tc._experts_implementation}; PLE {ple.kind}; {len(jobs)} contexts, "
          f"{sum(len(q) for q in seqs.values())} ids; built {time.time() - t0:.1f}s", flush=True)
    for k, q in seqs.items():
        print(f"  {k}: {T[k]} prompt + {len(q) - T[k]} forced ids, chunk {chunk[k]}")
    passes = max(-(-len(q) // chunk[k]) for k, q in seqs.items())
    for n in range(passes):
        t1 = time.time()
        items, keys = [], []
        for k, q in seqs.items():
            a0 = n * chunk[k]
            if a0 < len(q):
                items.append((q[a0:a0 + chunk[k]], a0, state[k]))
                keys.append(k)
        filled = lazy.filled
        out = step_many(items, keys)
        with torch.no_grad():
            for k, (part, a0, _), R in zip(keys, items, out):
                q, ids_t = seqs[k], torch.tensor(seqs[k])
                for b0 in range(0, R.shape[0], 256):       # 256 rows at a time: a 2048-row f32 block is 2 GB
                    lf = final_logits(model, R[b0:b0 + 256]).float().cpu()
                    ra = a0 + b0
                    lo, hi = ra, min(ra + lf.shape[0], T[k] - 1)
                    if hi > lo:
                        nll[k][lo:hi] = -torch.log_softmax(lf[: hi - lo], -1).gather(-1, ids_t[lo + 1:hi + 1, None])[:, 0]
                    if ra + lf.shape[0] > T[k] - 1:
                        rows[k].append(lf[max(0, T[k] - 1 - ra):].clone())
        mem = ""
        if dev.type == "xpu":
            # the caches grow by a chunk each pass, so the allocator's freed blocks never fit the next, larger
            # tensors: kept, they fill the card by ~58k positions and a driver allocation fails (error 40)
            mem = (f", device {torch.xpu.memory_allocated(dev) / 2**30:.1f} GiB in use, "
                   f"{torch.xpu.memory_reserved(dev) / 2**30:.1f} reserved")
            torch.xpu.empty_cache()
        print(f"pass {n + 1}/{passes}: {len(items)} contexts, {sum(len(i[0]) for i in items)} ids, "
              f"{time.time() - t1:.1f}s ({lazy.filled - filled} expert dequants){mem}", flush=True)
    rec.remove()
    os.makedirs(a.out, exist_ok=True)
    for k, ids, force in jobs:
        g, n_rows = len(force), len(seqs[k])
        t = rec.tensors(k)
        t["logits"] = torch.cat(rows[k], 0).contiguous()
        t["tokens"] = torch.tensor(force, dtype=torch.int32)
        t["nll"] = nll[k].float().contiguous()
        if t["logits"].shape[0] != g + 1:
            die(f"{k}: {t['logits'].shape[0]} logits rows, expected {g + 1}")
        for i in range(tc.num_hidden_layers if not getattr(tc, "q4_dense", 0) else 0):
            for name in ("route.ids", "route.w", "route.gap"):
                if t[f"{name}.L{i}"].shape[0] != n_rows:
                    die(f"{k}: {name}.L{i} has {t[f'{name}.L{i}'].shape[0]} rows, expected {n_rows}")
        if t["ple.ids"].shape[0] != n_rows:
            die(f"{k}: ple.ids has {t['ple.ids'].shape[0]} rows, expected {n_rows}")
        if not torch.isfinite(t[f"H.L{tc.num_hidden_layers - 1}"].float()).all():
            die(f"{k}: the last layer's output has NaN/Inf - the weights are wrong")
        print(f"{k}:")
        for line in gap_summary(t, tc):
            print("  " + line)
        c = chunk[k] if chunk[k] < n_rows else 0
        meta = {"snapshot": os.path.abspath(a.snapshot), "prompt": os.path.abspath(os.path.join(a.dir, f"{k}.prompt.ids")),
                "n_prompt": str(T[k]), "gen": str(g), "layers": str(tc.num_hidden_layers), "chunk": str(c),
                "ple": ple.kind, "force": os.path.abspath(os.path.join(a.dir, f"{k}.force.ids")),
                "continuation": "teacher-forced in the prompt pass (qwen4exp_ref.py forced)",
                "bf16": " ".join(a.bf16),
                "dtype": a.dtype, "state_format": "", "lm_head": a.lm_head, "vocab_used": str(tc.vocab_size),
                "route_replay": "", "route_rejects": "0", "route_row0": str(((T[k] - 1) // (c or n_rows)) * (c or n_rows)),
                "act_row0": str(T[k]), "logits_row0": str(T[k] - 1), "qsa_row0": str(QSA_DENSE_ROWS),
                "attn_implementation": "eager", "experts_implementation": tc._experts_implementation,
                "transformers": transformers_version(), "torch": torch.__version__, "device": dev_mod.describe(dev),
                "ppl": f"{math.exp(float(nll[k].double().mean())) if T[k] > 1 else float('nan'):.6g}",
                "model": "Qwen3.8-Flash-Next (Qwen4ExpForCausalLM, tools/oracle/qwen4exp_ref.py, layer-streamed)"}
        path = os.path.join(a.out, f"{k}.golden.safetensors")
        save_file(t, path + ".partial", metadata=meta)
        os.replace(path + ".partial", path)
        print(f"wrote {path}: {len(t)} tensors; prompt ppl {meta['ppl']}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    peak = f", device peak {torch.xpu.max_memory_allocated(dev) / 2**30:.1f} GiB" if dev.type == "xpu" else ""
    print(f"wall {time.time() - t0:.1f}s, peak RSS {rss:.1f} GiB{peak}, prefetch wait {pf.seconds:.1f}s")


def ple_source(snapshot: str, spec: str) -> str:
    if spec in ("bf16", "", None):
        return snapshot
    if spec.startswith("bf16:"):
        return spec[5:]
    if spec.startswith("int8:"):
        return spec
    die(f"--ple {spec}: bf16, bf16:<snapshot> or int8:<dir>")


# ------------------------------------------------------------------------------------------------
# image prompts

def image_pixels(snapshot: str, raw: dict, images, min_pixels: int, max_pixels: int):
    """PIL images -> (pixel_values [patches][1536], image_grid_thw [n][3]): the Qwen2VL processor with the
    checkpoint's patch / merge / mean / std and the size limits the server runs (b70-serve --vision-max-pixels)."""
    from transformers import Qwen2VLImageProcessor
    v = raw["vision_config"]
    path = os.path.join(snapshot, "preprocessor_config.json")
    pre = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    proc = Qwen2VLImageProcessor(patch_size=v["patch_size"], temporal_patch_size=v["temporal_patch_size"],
                                 merge_size=v["spatial_merge_size"], image_mean=pre.get("image_mean", [0.5] * 3),
                                 image_std=pre.get("image_std", [0.5] * 3),
                                 size={"shortest_edge": min_pixels, "longest_edge": max_pixels})
    out = proc(images, return_tensors="pt")
    return out["pixel_values"], out["image_grid_thw"]


@torch.no_grad()
def image_features(snapshot: str, raw: dict, pixel_values: torch.Tensor, grid_thw: torch.Tensor, dtype: torch.dtype):
    """The family's vision tower (sdpa attention) over the snapshot's model.visual.* weights, weights and
    activations in `dtype` (bf16 as the served model runs it): the merged features [sum(grid) / 4][out_hidden]."""
    cfg_mod = importlib.import_module(f"transformers.models.{FAMILY}.configuration_{FAMILY}")
    vcfg = getattr(cfg_mod, FAMILIES[FAMILY] + "VisionConfig")(**raw["vision_config"])
    vcfg._attn_implementation = "sdpa"
    tower = getattr(mq(), FAMILIES[FAMILY] + "VisionModel")(vcfg).eval()
    state = _load("qwen4_vision_ref").load_visual_state(snapshot)
    tower.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    for p in tower.parameters():   # not tower.to(dtype): from_pretrained keeps the rotary frequencies fp32
        p.data = p.data.to(dtype)
    return tower(pixel_values.to(dtype), grid_thw=grid_thw).pooler_output


@torch.no_grad()
def image_prompt_inputs(model, raw: dict, ids: list[int], feats: torch.Tensor, grids: torch.Tensor):
    """What the conditional model's forward feeds its text model for a prompt whose image pads are expanded: the
    embeddings with the image features in the pads' rows [1][T][H], and the 3-axis position ids [3][1][T] that
    compute_3d_position_ids gives; also the rope delta (the next token's position is its index plus this)."""
    cfg_mod = importlib.import_module(f"transformers.models.{FAMILY}.configuration_{FAMILY}")
    cfg = getattr(cfg_mod, FAMILIES[FAMILY] + "Config")(**{k: v for k, v in raw.items() if k != "quantization_config"})
    with torch.device("meta"):
        shell = Q("Model")(cfg)
    x = torch.tensor([ids])
    pads = x == cfg.image_token_id
    embeds = model.model.embed_tokens(x)
    embeds = embeds.masked_scatter(pads.unsqueeze(-1), feats.to(embeds.dtype))
    positions = shell.compute_3d_position_ids(input_ids=x, inputs_embeds=embeds, image_grid_thw=grids,
                                              mm_token_type_ids=pads.int())
    return embeds, positions, int(shell.rope_deltas[0, 0])


@torch.no_grad()
def greedy_image(model, ids: list[int], embeds: torch.Tensor, positions: torch.Tensor, delta: int, gen: int,
                 chunk: int = 0, stop=(), force: list[int] | None = None):
    """The prompt's prefill, then up to `gen` tokens (greedy, or `force`'s), ending after one of `stop`. Returns
    (tokens, logits): the f32 logits [len(tokens)][V] each token was chosen from."""
    last = []
    cache = forward_chunks(model, ids, chunk, embeds=embeds, positions=positions, logits_to_keep=1,
                           on_logits=lambda _r0, lg: last.append(lg[-1].float()))
    rows, tokens = [last[-1]], []
    for step in range(gen):
        nxt = force[step] if force is not None else int(rows[-1].argmax())
        tokens.append(nxt)
        if nxt in stop or step + 1 == gen:
            break
        pos = torch.full((3, 1, 1), cache.get_seq_length() + delta)
        out = model(input_ids=torch.tensor([[nxt]]), position_ids=pos, cache=cache, use_cache=True)
        cache = out.cache
        rows.append(out.logits[0, -1].float())
    return tokens, torch.stack(rows)


def cmd_image(a) -> None:
    from PIL import Image
    from transformers import PreTrainedTokenizerFast
    t0 = time.time()
    torch.manual_seed(0)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    tc = text_config(a.snapshot, a.layers, a.experts, dtype=dtype)
    require_cacheable(tc)
    if (a.lm_head == "int8" or a.hc == "int8") and dtype != torch.float32:
        die("--lm-head int8 / --hc int8 are quantisation-aware fp32 judges: use --dtype fp32")
    raw = read_config(a.snapshot)
    tok = PreTrainedTokenizerFast(tokenizer_file=a.tokenizer or os.path.join(a.snapshot, "tokenizer.json"))
    template = open(os.path.join(a.snapshot, "chat_template.jinja"), encoding="utf-8").read()
    content = [{"type": "image"} for _ in a.image] + [{"type": "text", "text": a.question}]
    text = tok.apply_chat_template([{"role": "user", "content": content}], chat_template=template, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    pixels, grids = image_pixels(a.snapshot, raw, [Image.open(p).convert("RGB") for p in a.image], a.min_pixels,
                                 a.max_pixels)
    merged = (grids.prod(-1) // raw["vision_config"]["spatial_merge_size"] ** 2).tolist()
    pad, ids = raw["image_token_id"], []
    for t in tok(text, add_special_tokens=False)["input_ids"]:
        ids += [pad] * merged.pop(0) if t == pad else [t]
    if merged:
        die(f"the chat template rendered fewer image pads than the {len(a.image)} images")
    feats = image_features(a.snapshot, raw, pixels, grids, dtype)
    print(f"{len(ids)} prompt ids, images {[tuple(g) for g in grids.tolist()]} -> {len(feats)} features; "
          f"vision {time.time() - t0:.1f}s", flush=True)
    ple = ple_table(ple_source(a.snapshot, a.ple), tc)
    model, pf, lazy = build_streamed(a.snapshot, tc, ple, hc8=a.hc == "int8")
    if a.lm_head == "int8":
        with torch.no_grad():
            model.lm_head.weight = torch.nn.Parameter(_load("int8_sim").int8_head_weight(model.lm_head.weight),
                                                      requires_grad=False)
    embeds, positions, delta = image_prompt_inputs(model, raw, ids, feats, grids)
    eos = tc.eos_token_id if isinstance(tc.eos_token_id, list) else [tc.eos_token_id]
    t1 = time.time()
    tokens, logits = greedy_image(model, ids, embeds, positions, delta, a.gen, auto_chunk(len(ids), a.chunk),
                                  stop=[tok.convert_tokens_to_ids("<|im_end|>")] + eos)
    print(f"prompt and {len(tokens)} tokens {time.time() - t1:.1f}s ({lazy.filled} expert dequants)", flush=True)
    steps = []
    for tk, row in zip(tokens, logits):
        top = row.topk(5)
        steps.append({"token": tk, "text": tok.decode([tk]), "margin": float(top.values[0] - top.values[1]),
                      "top5": [{"id": i, "text": tok.decode([i]), "logit": float(v)}
                               for v, i in zip(top.values.tolist(), top.indices.tolist())]})
        print(f"  {tok.decode([tk])!r:>10} margin {steps[-1]['margin']:.3f}  "
              + "  ".join(f"{tok.decode([i])!r} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
    print(f"answer: {tok.decode(tokens)!r}")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"images": a.image, "question": a.question, "dtype": a.dtype, "lm_head": a.lm_head, "hc": a.hc,
                   "grids": grids.tolist(),
                   "prompt_ids": len(ids), "ids": ids, "positions": positions[:, 0].tolist(), "rope_delta": delta,
                   "answer": tok.decode(tokens), "steps": steps}, f)


# ------------------------------------------------------------------------------------------------
# ppl

def tokenize_text(snapshot: str, path: str) -> list[int]:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(snapshot, "tokenizer.json"))
    text = open(path, encoding="utf-8").read().rstrip("\n")
    return tok.encode(text, add_special_tokens=False).ids


def cmd_ppl(a) -> None:
    t0 = time.time()
    tc = text_config(a.snapshot, a.layers, a.experts)
    require_cacheable(tc)
    model, pf, lazy = build_streamed(a.snapshot, tc, ple_table(ple_source(a.snapshot, a.ple), tc))
    srcs = [(n, tokenize_text(a.snapshot, p)) for n, p in (x.split("=", 1) for x in a.text)]
    srcs += [(n, read_ids(p)) for n, p in (x.split("=", 1) for x in a.ids)]
    if not srcs:
        die("ppl: no --text / --ids")
    for name, ids in srcs:
        ids = ids[: a.max_tokens]
        tot, n = 0.0, 0
        ids_t = torch.tensor(ids)

        def on_logits(r0, lg):
            nonlocal tot, n
            for b0 in range(0, lg.shape[0], 256):
                ra = r0 + b0
                b_ = min(ra + min(256, lg.shape[0] - b0), len(ids) - 1)
                if b_ > ra:
                    lp = torch.log_softmax(lg[b0:b0 + b_ - ra].float(), -1).gather(-1, ids_t[ra + 1:b_ + 1, None])[:, 0]
                    tot -= float(lp.double().sum())
                    n += b_ - ra
        t1 = time.time()
        forward_chunks(model, ids, auto_chunk(len(ids), a.chunk), on_logits=on_logits)
        print(f"ppl {name}: {math.exp(tot / max(n, 1)):.4f} over {n} predicted tokens ({len(ids)} ids, "
              f"{tc.num_hidden_layers} layers, {time.time() - t1:.0f}s)", flush=True)
    print(f"wall {time.time() - t0:.0f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB")


# ------------------------------------------------------------------------------------------------
# kv8: the int8 KV cache's error on this model - Qwen3.8's method
# (kv_int8_probe.py): one teacher-forced forward per arm over the same
# ids, every arm's logits against the bf16-KV arm's, row by row. Arms (the QSA layers' attention, eager_attention_forward
# patched; the indexer's compressed keys are untouched in every arm):
#   bf16     the reference's own eager attention (the reference arm)
#   int8     K and V as the rotated int8 cache gives them back (int8_sim.kv8_fq: Qwen3.8's rotkv, kv8.h's codes and
#            fp16 scales, per position and KV head over 256), rounded to bf16 as a widened row is
#   f32attn  the control: the attention in fp32 with no quantisation (q, K, V and the softmax's P in fp32)
# A flip is a row whose argmax differs from the reference's; a near tie when the reference's own logit gap between the
# two ids is <= 0.05.

KV8_ARMS = ("bf16", "int8", "f32attn")


def kv8_attention(arm: str):
    m = mq()
    orig = m.eager_attention_forward
    if arm == "bf16":
        return orig
    if arm == "int8":
        fq = _load("int8_sim").kv8_fq

        def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
            return orig(module, query, fq(key).to(key.dtype), fq(value).to(value.dtype), attention_mask, scaling,
                        dropout, **kw)
        return attn

    def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        k = m.repeat_kv(key.float(), module.num_key_value_groups)
        v = m.repeat_kv(value.float(), module.num_key_value_groups)
        w = torch.matmul(query.float(), k.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask.float()
        w = torch.softmax(w, -1)
        return torch.matmul(w, v).to(query.dtype).transpose(1, 2).contiguous(), None
    return attn


def kv8_compare(ref: torch.Tensor, lg: torch.Tensor) -> dict:
    """Per row of fp32 logits [n][V] against the reference arm's: argmax differs, the reference's gap between its
    argmax and lg's, cosine, KL(p_ref || p_lg) in fp64."""
    am0, am = ref.argmax(-1), lg.argmax(-1)
    gap = ref.gather(-1, am0[:, None])[:, 0] - ref.gather(-1, am[:, None])[:, 0]
    lp0, lp = torch.log_softmax(ref.double(), -1), torch.log_softmax(lg.double(), -1)
    return {"diff": am0 != am, "gap": gap, "cos": F.cosine_similarity(ref.double(), lg.double(), -1),
            "kl": (lp0.exp() * (lp0 - lp)).sum(-1)}


def kv8_line(name: str, arm: str, rows: str, c: dict) -> str:
    diff = c["diff"]
    near = diff & (c["gap"] <= 0.05)
    return (f"| {name} | {rows} | {arm} | {int(diff.sum())} | {int((diff & ~near).sum())} | {float(c['cos'].min()):.6f} | "
            f"{float(c['cos'].mean()):.8f} | {float(c['kl'].mean()):.3e} | {float(c['kl'].max()):.3e} |")


def cmd_kv8(a) -> None:
    t0 = time.time()
    arms = a.arms.split(",")
    if arms[0] != "bf16" or any(x not in KV8_ARMS for x in arms):
        die(f"--arms {a.arms}: bf16 first (the reference), then any of {KV8_ARMS[1:]}")
    tc = text_config(a.snapshot, a.layers, a.experts)
    require_cacheable(tc)
    model, pf, lazy = build_streamed(a.snapshot, tc, ple_table(ple_source(a.snapshot, a.ple), tc))
    srcs = []
    for x in a.ids:   # NAME=PROMPT[+CONTINUATION]: the continuation's rows are counted apart
        name, files = x.split("=", 1)
        parts = [read_ids(p) for p in files.split("+")]
        srcs.append((name, parts[0] + (parts[1] if len(parts) > 1 else []), len(parts[0])))
    if not srcs:
        die("kv8: no --ids")
    m = mq()
    orig = m.eager_attention_forward
    os.makedirs(a.out, exist_ok=True)
    lines = ["| source | rows | arm | argmax diff | of them gap > 0.05 | cos min | cos mean | KL mean | KL max |",
             "|---|---|---|---:|---:|---:|---:|---:|---|"]
    try:
        for name, ids, n_prompt in srcs:
            ids = ids[: a.max_tokens]
            row0 = max(0, min(a.row0, len(ids) - 1))
            ref, res = None, {}
            for arm in arms:
                m.eager_attention_forward = kv8_attention(arm)
                got = []

                def on_logits(r0, lg):
                    if r0 + lg.shape[0] > row0:
                        got.append(lg[max(0, row0 - r0):].float().clone())
                t1 = time.time()
                forward_chunks(model, ids, auto_chunk(len(ids), a.chunk), on_logits=on_logits)
                lg = torch.cat(got, 0)
                print(f"kv8 {name} {arm}: {len(ids)} ids, rows {row0}..{len(ids) - 1}, {time.time() - t1:.0f}s",
                      flush=True)
                if ref is None:
                    ref = lg
                    continue
                blocks = [kv8_compare(ref[i:i + 256], lg[i:i + 256]) for i in range(0, len(lg), 256)]
                res[arm] = {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}
                del lg
            torch.save({"rows": (row0, len(ids), n_prompt), "argmax": ref.argmax(-1), **res},
                       os.path.join(a.out, f"{name}.kv8.pt"))
            for arm, c in res.items():
                p = max(0, n_prompt - row0)
                lines.append(kv8_line(name, arm, f"{row0}..{len(ids) - 1}", c))
                if 0 < p < len(c["diff"]):
                    lines.append(kv8_line(name, arm, f"continuation {n_prompt}..{len(ids) - 1}",
                                          {k: v[p:] for k, v in c.items()}))
            del ref
            print("\n".join(lines), flush=True)
    finally:
        m.eager_attention_forward = orig
    with open(os.path.join(a.out, "kv8.md"), "w") as f:
        f.write(f"{tc.num_hidden_layers} layers, chunk {a.chunk}, arms {a.arms}\n\n" + "\n".join(lines) + "\n")
    print(f"wall {time.time() - t0:.0f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB, "
          f"{lazy.filled} expert dequants, prefetch wait {pf.seconds:.1f}s")


# ------------------------------------------------------------------------------------------------
# hfcheck: transformers' own indexer against the port's cache, on any weights (--layers N)

def cmd_hfcheck(a) -> None:
    t0 = time.time()
    tc = text_config(a.snapshot, a.layers, a.experts)
    require_cacheable(tc)
    ple = ple_table(ple_source(a.snapshot, a.ple), tc)
    if a.prompt:
        ids = read_ids(a.prompt)[: a.n]
    else:
        g = torch.Generator().manual_seed(1234)
        ids = torch.randint(0, tc.vocab_size, (a.n,), generator=g).tolist()
    res = {}
    for arm, own in (("port", False), ("transformers", True)):
        model, pf, _ = build_streamed(a.snapshot, tc, ple, own_indexer=own)
        rec = Recorder(model, tc, act_from=0)
        rows = []
        cache = forward_chunks(model, ids, 0, rec=rec, on_logits=lambda r0, lg: rows.append(lg), logits_to_keep=64)
        toks = []
        for step in range(a.gen):
            nxt = int(rows[-1][-1].float().argmax())
            toks.append(nxt)
            rec.base[0] = len(ids) + step
            out = model(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
            cache = out.cache
            rows.append(out.logits[0])
        rec.remove()
        t = {k: v for k, v in rec.tensors().items() if k.startswith(("H.", "mixer.", "moe.", "route."))}
        t["logits"] = torch.cat(rows)
        res[arm] = (t, toks)
        print(f"hfcheck {arm}: {len(ids)} ids + {a.gen} steps, {time.time() - t0:.0f}s", flush=True)
        del model, pf
    (pt, ptok), (ht, htok) = res["port"], res["transformers"]
    bad = [k for k in ht if not torch.equal(pt[k], ht[k])]
    print(f"hfcheck: {len(ht)} tensors, greedy {ptok} vs {htok}; differing: {bad[:8] if bad else 'none'}")
    if bad or ptok != htok:
        print("hfcheck: FAIL (the cached indexer is not transformers' arithmetic on these weights)")
        sys.exit(1)
    print(f"hfcheck: BITWISE ({tc.num_hidden_layers} layers, {len(ids)} ids: the QSA selection active past "
          f"{QSA_DENSE_ROWS - 1})")


# ------------------------------------------------------------------------------------------------
# trace: teacher-forced routes for P0.6 / P0.8

class OnormTap:
    """The routed experts' output norm per (row, slot) - REAP's ||f_e(x)|| - from grouped_mm's own down
    projection (transformers.integrations.moe._grouped_linear's second call, sorted by expert), un-permuted
    by the same torch.sort the implementation does. Values are only read, never changed."""

    def __init__(self, model_or_layers):
        import transformers.integrations.moe as moe
        layers = list(model_or_layers.model.layers) if hasattr(model_or_layers, "model") else list(model_or_layers)
        self.moe, self.orig = moe, moe._grouped_linear
        self.calls: list = []
        self.active = False
        self.rows: dict = {}

        def wrapped(*args, **kw):
            out = self.orig(*args, **kw)
            if self.active:
                self.calls.append(out)
            return out
        moe._grouped_linear = wrapped
        self.hooks = []
        for i, layer in enumerate(layers):
            self.hooks.append(layer.mlp.experts.register_forward_pre_hook(self._pre))
            self.hooks.append(layer.mlp.experts.register_forward_hook(self._post(i)))
        self.key = 0

    def _pre(self, _m, _a):
        self.calls, self.active = [], True

    def _post(self, i):
        def fn(mod, args, _out):
            self.active = False
            if mod.config._experts_implementation != "grouped_mm" or len(self.calls) != 2:
                raise RuntimeError("the onorm tap reads grouped_mm's two grouped linears")
            idx = args[1]
            _, perm = torch.sort(idx.reshape(-1))
            norm_sorted = self.calls[1].float().norm(dim=-1)
            onorm = torch.empty_like(norm_sorted)
            onorm[perm] = norm_sorted
            self.rows.setdefault(self.key, {}).setdefault(i, []).append(onorm.view(idx.shape).clone())
        return fn

    def close(self):
        self.moe._grouped_linear = self.orig
        for h in self.hooks:
            h.remove()


def opencode_sources(d: str) -> list[tuple[str, list[int]]]:
    """mtp_accept.py's reader of a recorded opencode session (request log): each turn's
    prompt ids followed by its output ids, teacher-forced. The log's ids are Qwen3.8's tokenizer's, which
    this model's is (the facts sheet's token section)."""
    acc = _load("mtp_accept")
    turns, _ = acc.opencode_sources(d, 10**12, 10**12)
    return [(re.sub(r"[^A-Za-z0-9_.-]", "_", name).removesuffix(".json"), list(ctx) + list(cont))
            for name, ctx, cont in turns]


def trace_routes(model, pf, tc, sources: list[tuple[str, list[int]]], chunk: int, head=None) -> dict:
    """Teacher-forced routes for `sources` (name, ids) in ONE layer-major pass per chunk round (no
    generation): {name: {"ids": i32 [T][L][k] ascending, "p": f32 renormalised fp32 probabilities,
    "onorm": f32 ||f_e(x)||, and with `head` the MTP head's step-1 routes "mtp_ids" / "mtp_p" /
    "mtp_onorm" [T][k] (row T-1: -1 / 0)}}."""
    rec = Recorder(model, tc, acts=False, want_p=True)
    tap = OnormTap(model)
    step = layer_major(model, pf, rec, tap)
    states = [{} for _ in sources]
    Rs = [[] for _ in sources]
    longest = max(len(ids) for _, ids in sources)
    c = chunk if chunk > 0 else longest
    try:
        for c0 in range(0, longest, c):
            items, where = [], []
            for j, (_, ids) in enumerate(sources):
                if c0 < len(ids):
                    items.append((ids[c0:c0 + c], c0, states[j]))
                    where.append(j)
            for j, R in zip(where, step(items, keys=where)):
                Rs[j].append(R)
    finally:
        rec.remove()
        tap.close()
    L = tc.num_hidden_layers
    out = {}
    for j, (name, ids) in enumerate(sources):
        r = rec.rows[j]
        ids_t = torch.stack([torch.cat(r[f"route.ids.L{i}"]) for i in range(L)], 1)
        p_t = torch.stack([torch.cat(r[f"route.p.L{i}"]) for i in range(L)], 1)
        on_t = torch.stack([torch.cat(tap.rows[j][i]) for i in range(L)], 1)
        order = ids_t.argsort(-1)
        o = {"ids": ids_t.gather(-1, order).contiguous(), "p": p_t.gather(-1, order).contiguous(),
             "onorm": on_t.gather(-1, order).contiguous()}
        if o["ids"].shape[0] != len(ids):
            raise RuntimeError(f"{name}: {o['ids'].shape[0]} rows, expected {len(ids)}")
        if head is not None:
            o.update(head.trace_routes(torch.cat(Rs[j]), ids, chunk=c))
        out[name] = o
    return out


def cmd_trace(a) -> None:
    from safetensors.torch import save_file
    t0 = time.time()
    tc = text_config(a.snapshot, a.layers, a.experts)
    require_cacheable(tc)
    srcs = []
    for s in a.source:
        name, _, path = s.partition(":")
        srcs.append((name, read_ids(path)[: a.max_tokens]))
    if a.opencode:
        srcs += opencode_sources(a.opencode)
    if not srcs:
        die("trace: no --source")
    os.makedirs(a.out, exist_ok=True)
    todo = [(n, ids) for n, ids in srcs if not os.path.exists(os.path.join(a.out, f"{n}.routes.safetensors"))]
    print(f"trace: {len(srcs)} sources, {len(srcs) - len(todo)} already written, chunk {a.chunk}, batch {a.batch}")
    model, pf, lazy = build_streamed(a.snapshot, tc, ple_table(ple_source(a.snapshot, a.ple), tc))
    head = None
    if a.mtp and any(k.startswith("mtp.") for k in model.q4_ckpt.keys()):
        head = _load("qwen4exp_mtp").MtpHead(a.snapshot, tc, model=model)
    L, k = tc.num_hidden_layers, tc.num_experts_per_tok
    for b0 in range(0, len(todo), a.batch):
        batch = todo[b0:b0 + a.batch]
        t1 = time.time()
        res = trace_routes(model, pf, tc, batch, a.chunk if a.chunk > 0 else 2048, head)
        for name, ids in batch:
            o = res[name]
            meta = {"model": "Qwen3.8-Flash-Next", "checkpoint": os.path.abspath(a.snapshot),
                    "checkpoint_revision": os.path.basename(os.path.normpath(a.snapshot)),
                    "transformers": transformers_version(), "source": name, "T": str(len(ids)), "layers": str(L),
                    "top_k": str(k), "experts": str(tc.num_experts), "chunk": str(a.chunk),
                    "format": TRACE_FORMAT}
            save_file(o, os.path.join(a.out, f"{name}.routes.safetensors"), metadata=meta)
            distinct = [int(torch.unique(o["ids"][:, i]).numel()) for i in range(L)]
            print(f"trace {name}: {len(ids)} tokens; distinct experts per layer min {min(distinct)} median "
                  f"{sorted(distinct)[L // 2]} max {max(distinct)}", flush=True)
        print(f"trace batch of {len(batch)}: {time.time() - t1:.0f}s ({lazy.filled} expert dequants so far)", flush=True)
    print(f"wall {time.time() - t0:.0f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB")


TRACE_FORMAT = ("ids i32 [T][L][k]: each row's top-k per layer, ascending expert id; p f32 [T][L][k]: the router's "
                "renormalised fp32 probabilities (before the bf16 cast) aligned with ids; onorm f32 [T][L][k]: the L2 "
                "norm of each routed expert's output (bf16, before the routing weight: REAP's ||f_e(x)||); mtp_ids / "
                "mtp_p / mtp_onorm [T][k]: the MTP head's step-1 routes on (R_t, t+1) - row T-1 has no next token "
                "(-1 / 0)")


# ------------------------------------------------------------------------------------------------
# torch's CPU topk on exact ties

def topk_ties() -> list[str]:
    """Which index torch.topk returns on planted exact ties at the cut: fp32 [600] at 512 / 513 (the QSA
    selection, M:773) and fp32 softmax [512] at 10 / 11 (the router, M:987)."""
    out = []
    g = torch.Generator().manual_seed(0)
    for n, k, what in ((600, 512, "QSA top-512 of 600 blocks"), (512, 10, "router top-10 of 512")):
        lower, stable, trials = 0, 0, 50
        for t in range(trials):
            v = torch.rand(n, generator=g)
            order = v.argsort(descending=True)
            a, b = sorted(order[k - 1:k + 1].tolist())       # the k-th and (k+1)-th: make them an exact tie
            v[b] = v[a]
            if what.startswith("router"):
                v = torch.softmax(torch.log(v) * 5, -1)       # probabilities with the tie kept exact
                if v[a] != v[b]:
                    continue
            idx = v.topk(k).indices.tolist()
            lower += (a in idx) and (b not in idx)
            stable += idx == v.topk(k).indices.tolist()
        out.append(f"{what}: the lower index wins the tie at the cut in {lower}/{trials} trials; "
                   f"repeat calls identical {stable}/{trials} (torch {torch.__version__})")
    return out


def cmd_facts(a) -> None:
    facts.main([a.snapshot] + (["--qwen38-tokenizer", a.qwen38_tokenizer] if a.qwen38_tokenizer else []))
    tc = text_config(a.snapshot)
    ck = Ckpt(a.snapshot)
    names = {k for k in ck.keys() if not k.startswith("model.visual.")}
    for form in ("bf16", "ours", "tiny"):
        want = set(expected_names(tc, form))
        if want == names:
            print(f"expected_names(tc, {form!r}) == the checkpoint's {len(names)} text tensors")
            break
    else:
        best = min(("bf16", "ours", "tiny"), key=lambda f: len(set(expected_names(tc, f)) ^ names))
        want = set(expected_names(tc, best))
        print(f"no form matches; nearest {best}: missing {sorted(want - names)[:5]}, extra {sorted(names - want)[:5]}")
    for line in topk_ties():
        print(line)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("snapshot")
        p.add_argument("--layers", type=int)
        p.add_argument("--experts", default=DEFAULT_EXPERTS, choices=["grouped_mm", "eager"])
        p.add_argument("--ple", default="bf16", help="bf16 (the snapshot's shards), bf16:<snapshot>, int8:<dir>")
        p.add_argument("--chunk", type=int, default=-1, help="prefill chunk (-1: whole up to 4096 ids, else 2048)")
    r = sub.add_parser("run")
    common(r)
    r.add_argument("--prompt", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gen", type=int, default=32)
    r.add_argument("--max-prompt", type=int, default=65536)
    r.add_argument("--logits-tail", type=int, default=1024, help="keep logits from row T - L (-1: all)")
    r.add_argument("--act-tail", type=int, default=256, help="keep H / mixer / moe from row T - A (-1: all)")
    r.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    r.add_argument("--lm-head", choices=["bf16", "int8"], default="bf16", help="int8-aware fp32 reference head")
    r.add_argument("--hc", choices=["bf16", "int8"], default="bf16",
                   help="the hyper-connection mixers as the checkpoint's bf16 or the engine's int8 g32 (fp32 only)")
    r.add_argument("--vocab-used", type=int, help="usable output ids (state dump: 248077, capped at config vocab)")
    r.add_argument("--cycle", type=int, default=0, help="cycle prompt ids to this many positions (prefill gate: 4500)")
    r.add_argument("--state-dump", action="store_true", help="save prompt-boundary state and last-chunk decisions")
    r.add_argument("--engine-routes", help="engine route trace: replay only f32-judged bf16-ulp boundary ties")
    r.add_argument("--force", help="teacher-force the continuation on these ids instead of greedy (the bf16 twin)")
    r.add_argument("--expert-override", action="append", default=[],
                   help="a file of chosen layers' routed experts (f32, dequantised) replacing the checkpoint's")
    r.add_argument("--device", default="cpu", help="cpu, or a GPU (xpu): the fp32 math there (device.py, fp32 only)")
    p = sub.add_parser("ppl")
    common(p)
    p.add_argument("--text", action="append", default=[], help="NAME=FILE (tokenized by the snapshot's tokenizer.json)")
    p.add_argument("--ids", action="append", default=[], help="NAME=FILE")
    p.add_argument("--max-tokens", type=int, default=4096)
    k = sub.add_parser("kv8")
    common(k)
    k.add_argument("--ids", action="append", default=[], help="NAME=PROMPT[+CONTINUATION] (ids files)")
    k.add_argument("--out", required=True)
    k.add_argument("--arms", default="bf16,int8,f32attn")
    k.add_argument("--row0", type=int, default=0, help="compare rows from this one (all: 0)")
    k.add_argument("--max-tokens", type=int, default=8192)
    h = sub.add_parser("hfcheck")
    common(h)
    h.add_argument("--prompt")
    h.add_argument("--n", type=int, default=2100)
    h.add_argument("--gen", type=int, default=4)
    t = sub.add_parser("trace")
    common(t)
    t.add_argument("--source", action="append", default=[], help="NAME:IDS_FILE")
    t.add_argument("--opencode", help="a recorded opencode session dir (mtp_accept.py's reader)")
    t.add_argument("--out", required=True)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--max-tokens", type=int, default=32768)
    t.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=True)
    fo = sub.add_parser("forced")
    common(fo)
    fo.add_argument("--dir", required=True, help="the forced contexts: <key>.prompt.ids + <key>.force.ids")
    fo.add_argument("--out", required=True, help="<key>.golden.safetensors for each (kept ones skipped)")
    fo.add_argument("--max-prompt", type=int, default=131072, help="prompt + forced ids, at most")
    fo.add_argument("--dtype", choices=["bf16", "fp32"], default="fp32")
    fo.add_argument("--lm-head", choices=["bf16", "int8"], default="bf16", help="int8-aware fp32 reference head")
    fo.add_argument("--hc", choices=["bf16", "int8"], default="bf16",
                    help="the hyper-connection mixers as the checkpoint's bf16 or the engine's int8 g32 (fp32 only)")
    fo.add_argument("--expert-override", action="append", default=[],
                    help="a file of chosen layers' routed experts (f32, dequantised) replacing the checkpoint's")
    fo.add_argument("--device", default="cpu", help="cpu, or a GPU (xpu): the fp32 math there (device.py)")
    fo.add_argument("--bf16", action="append", default=[], metavar="GROUP[:A-B]",
                    help="an int4 export's group (shared, routed, qsa, gdn, all) in layers A..B read bf16 from --bf16-from")
    fo.add_argument("--bf16-from", help="the bf16 original snapshot for --bf16")
    fo.add_argument("--attn-rows", type=int, default=0,
                    help="the QSA layers' eager attention this many query rows at a time (0: the whole chunk)")
    fo.add_argument("--no-scores", action="store_true",
                    help="no qsa.score / route.top rows: their host copy grows with the square of the context (~86 GB at 131k, 44 GB at 55k)")
    im = sub.add_parser("image")
    common(im)
    im.add_argument("--image", action="append", required=True, help="an image file; every one is in the one request")
    im.add_argument("--question", required=True)
    im.add_argument("--out", required=True, help="the answer's per-token top 5 as json")
    im.add_argument("--gen", type=int, default=8)
    im.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    im.add_argument("--tokenizer", help="tokenizer.json (default: the snapshot's)")
    im.add_argument("--min-pixels", type=int, default=65536, help="the processor's limits as b70-serve runs them")
    im.add_argument("--max-pixels", type=int, default=4194304)
    im.add_argument("--lm-head", choices=["bf16", "int8"], default="bf16", help="int8-aware fp32 reference head")
    im.add_argument("--hc", choices=["bf16", "int8"], default="bf16",
                    help="the hyper-connection mixers as the checkpoint's bf16 or the engine's int8 g32 (fp32 only)")
    f = sub.add_parser("facts")
    f.add_argument("snapshot")
    f.add_argument("--qwen38-tokenizer")
    for _p in sub.choices.values():
        cpu_bf16.add_argument(_p)
    return ap


def main() -> None:
    import importlib.util as _cl_util
    _cl = _cl_util.spec_from_file_location("cpu_lock", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_lock.py"))
    _cl_mod = _cl_util.module_from_spec(_cl)
    _cl.loader.exec_module(_cl_mod)
    a = build_parser().parse_args()
    if getattr(a, "device", "cpu") == "cpu":
        _cl_mod.hold()   # one CPU reference job at a time: refuse beside another
    cpu_bf16.install(a.exact_bf16_gemm)
    {"forced": cmd_forced, "run": cmd_run, "ppl": cmd_ppl, "kv8": cmd_kv8, "hfcheck": cmd_hfcheck, "image": cmd_image,
     "trace": cmd_trace, "facts": cmd_facts}[a.cmd](a)


if __name__ == "__main__":
    main()
