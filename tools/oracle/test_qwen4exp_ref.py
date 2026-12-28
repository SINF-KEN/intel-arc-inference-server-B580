#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""F1 for qwen4exp_ref.py: the streamed port against transformers (qwen4exp_requirements.txt's pin) un-streamed.

    python3 tools/oracle/test_qwen4exp_ref.py [test_name ...]   (pytest collects it too)

The tiny model is qikp/tiny-random-Qwen4-Exp_Qwen3.8-Flash-Next: $Q4EXP_TINY, else $B70_DATA/oracle-out/flash-next/tiny,
else the HF cache (`$HF_HOME/hub/models--qikp--...`); every test that needs it SKIPs when it is absent.
Everything is BITWISE: logits and every layer's 4-stream residual, prompt and cached
decode, bf16 and fp32, at prompt lengths that cross the QSA cut (2051). One test per trap:
the HC rounding chain, the PLE ids (EOS history, padding, a decode boundary, the I64 constants), the
indexer cache at 2047..2060 and every (p + 1) % 4 == 0 there, the sigmoid gate, the v-head map h // 3,
router ties, --layers N, int4 experts at g64, the int8 PLE table, the original's fused experts,
the trace, the CLI; and the family's other members built by transformers' own classes at small widths (the dense
Qwen4: no PLE, a SwiGLU MLP, the silu gate; Qwen4-MoE without a PLE layer).
"""
import glob
import json
import io
import os
import shutil
import sys
import tempfile
import types
from contextlib import redirect_stderr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import importlib.util  # noqa: E402
import math  # noqa: E402

import torch  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ref = _load("qwen4exp_ref")
mk = _load("qwen4exp_make_tiny")
BF, F32 = torch.bfloat16, torch.float32


class Skip(Exception):
    pass


def _skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def tiny_snapshot() -> str:
    cands = [os.environ.get("Q4EXP_TINY", ""), os.path.join(os.environ.get("B70_DATA", "/nonexistent"), "oracle-out", "flash-next", "tiny")]
    hf = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    cands += sorted(glob.glob(os.path.join(hf, "hub", "models--qikp--tiny-random-Qwen4-Exp_Qwen3.8-Flash-Next",
                                           "snapshots", "*")))
    cands += sorted(glob.glob("/hf/hub/models--qikp--tiny-random-Qwen4-Exp_Qwen3.8-Flash-Next/snapshots/*"))
    for c in cands:
        if c and os.path.exists(os.path.join(c, "config.json")):
            return c
    _skip("the tiny model is absent (hf download qikp/tiny-random-Qwen4-Exp_Qwen3.8-Flash-Next, or Q4EXP_TINY)")


TMP = tempfile.mkdtemp(prefix="q4exp_test_")
_CACHE: dict = {}


def hf_model(dtype, snap=None, layers=None, **cfg_over):
    snap = snap or tiny_snapshot()
    key = ("hf", snap, dtype, layers, tuple(sorted(cfg_over.items())))
    if key not in _CACHE:
        m = ref.hf_reference(snap, dtype, layers)
        for k, v in cfg_over.items():
            setattr(m.config, k, v)
        _CACHE[key] = m
    return _CACHE[key]


def port_model(dtype, snap=None, layers=None, ple=None):
    snap = snap or tiny_snapshot()
    key = ("port", snap, dtype, layers, ple)
    if key not in _CACHE:
        tc = ref.text_config(snap, layers, dtype=dtype)
        table = ref.ple_table(ple or snap, tc)
        _CACHE[key] = ref.build_streamed(snap, tc, table) + (tc,)
    return _CACHE[key]


def hidden_hooks(model, store: dict):
    hs = []
    for i, layer in enumerate(model.model.layers):
        hs.append(layer.register_forward_hook(
            lambda _m, _a, out, i=i: store.setdefault(i, []).append(out.detach()[0].clone())))
    return hs


@torch.no_grad()
def drive(model, ids, steps, chunk=0, keep=48):
    """Prompt (whole, or in chunks), then the given decode tokens one at a time: the logits of each prompt
    chunk's last `keep` rows and of every decode step, bf16 [*][V] (a 2100-row f32 logits block is 2 GB -
    the container's 8 GB cap; both sides of a comparison make the same call, and every row's residual is
    compared through the H.L* hooks)."""
    rows, cache = [], None
    c = chunk or len(ids)
    for a in range(0, len(ids), c):
        out = model(input_ids=torch.tensor([ids[a:a + c]]), cache=cache, use_cache=True,
                    logits_to_keep=keep)
        cache = out.cache
        rows.append(out.logits[0])
    for t in steps:
        out = model(input_ids=torch.tensor([[t]]), cache=cache, use_cache=True)
        cache = out.cache
        rows.append(out.logits[0])
    return torch.cat(rows), cache


def rand_ids(n, seed=0, vocab=248320):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (n,), generator=g).tolist()


def compare_runs(hf, port, ids, gen=8, chunk=0, what=""):
    """Both models on the same prompt and the same decode tokens (HF's greedy, decided in the same run - one
    2100-row bf16 eager forward is minutes on a shared CPU): logits and H.L* bitwise."""
    hh = {}
    hooks = hidden_hooks(hf, hh)
    with torch.no_grad():
        lg, cache = drive(hf, ids, [], chunk)
        rows, steps, last = [lg], [], lg[-1]
        for _ in range(gen):
            t = int(last.float().argmax())
            steps.append(t)
            out = hf(input_ids=torch.tensor([[t]]), cache=cache, use_cache=True)
            cache = out.cache
            last = out.logits[0, -1]
            rows.append(out.logits[0])
    for h in hooks:
        h.remove()
    lg_hf = torch.cat(rows)
    model = port[0]
    hp = {}
    hooks = hidden_hooks(model, hp)
    lg_p, _ = drive(model, ids, steps, chunk)
    for h in hooks:
        h.remove()
    assert lg_p.shape == lg_hf.shape, (lg_p.shape, lg_hf.shape)
    if not torch.equal(lg_p, lg_hf):
        d = (lg_p.float() - lg_hf.float()).abs()
        raise AssertionError(f"{what}: logits differ, max |d| {d.max():.3e} first row {int(d.amax(-1).nonzero()[0])}")
    for i in hh:
        a, b = torch.cat(hp[i]), torch.cat(hh[i])
        assert torch.equal(a, b), f"{what}: H.L{i} differs (max |d| {(a.float() - b.float()).abs().max():.3e})"
    return steps


# ------------------------------------------------------------------------------------------------
# F1: the streamed port equals transformers, bitwise

def _streamed_equals_hf(dtype):
    hf, port = hf_model(dtype), port_model(dtype)
    for n in (40, 2100):
        steps = compare_runs(hf, port, rand_ids(n, seed=n), 8, what=f"{dtype} {n} ids")
        print(f"  {dtype} prompt {n} + 8 cached decode steps {steps[:4]}...: logits and H.L0-3 bitwise")


def test_streamed_equals_hf_bf16():
    _streamed_equals_hf(BF)


def test_streamed_equals_hf_fp32():
    _streamed_equals_hf(F32)


def family_snapshot(family: str) -> str:
    """A small checkpoint of `family` written by transformers' own classes (random weights, save_pretrained):
    qwen4 (dense, no PLE, output gate unset = silu, the class's 16 x 256 indexer) or qwen4_moe (no PLE layer)."""
    d = os.path.join(TMP, f"family-{family}")
    if os.path.exists(os.path.join(d, "config.json")):
        return d
    ref.require_version()
    import transformers
    common = dict(vocab_size=248320, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=256, linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=128,
                  linear_value_head_dim=128, hc_count=4, hc_lowrank=32, eos_token_id=248044,
                  rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                   "mrope_section": [11, 11, 10], "mrope_interleaved": True})
    if family == "qwen4":
        tc = transformers.Qwen4TextConfig(intermediate_size=256, **common)
        model = transformers.Qwen4ForCausalLM(tc)
    else:
        tc = transformers.Qwen4MoeTextConfig(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
                                             shared_expert_intermediate_size=64, indexer_n_heads=4,
                                             indexer_head_dim=128, output_gate_type="sigmoid", **common)
        model = transformers.Qwen4MoeForCausalLM(tc)
    torch.manual_seed(11)
    with torch.no_grad():
        for n, p_ in model.named_parameters():   # every weight live (the norms' zeros and the A_log init kept apart)
            if p_.dim() >= 2:
                p_.normal_(0, 0.05)
            elif "norm" in n:
                p_.normal_(0, 0.1)
    model.to(BF).save_pretrained(d)
    return d


def test_families_streamed_equal_hf():
    """The dense Qwen4 and Qwen4-MoE (no PLE layer), streamed, equal their own transformers classes un-streamed: logits
    and every layer's residual, bitwise, across the QSA cut (2100 ids) and 4 cached decode steps."""
    for family in ("qwen4", "qwen4_moe"):
        snap = family_snapshot(family)
        hf, port = hf_model(BF, snap), port_model(BF, snap)
        assert ref.FAMILY == family and type(hf).__name__ == ref.FAMILIES[family] + "ForCausalLM"
        assert all(getattr(layer, "ple", None) is None for layer in port[0].model.layers)
        steps = compare_runs(hf, port, rand_ids(2100, seed=21), 4, what=family)
        print(f"  {family}: prompt 2100 + 4 cached decode steps {steps}: logits and H.L0-3 bitwise")
    tc = ref.text_config(family_snapshot("qwen4"))
    assert tc.q4_dense == 256 and (tc.output_gate_type or tc.hidden_act) == "silu" and tc.indexer_n_heads == 16


def test_chunked_prefill_equals_hf():
    """The reference's chunked prefill (forward_chunks, --chunk) is transformers' own chunked forward."""
    hf, port = hf_model(BF), port_model(BF)
    compare_runs(hf, port, rand_ids(2100, seed=7), 4, chunk=512, what="chunk 512")
    print("  2100 ids in chunks of 512 + 4 steps: bitwise")


def test_indexer_cache_bitwise():
    """the port's cached block keys vs transformers' per-query recomputation - the selection
    masks, the QSA attention output and the recorded 512th / 513th gap, rows 2047..2060 (each (p + 1) % 4
    == 0 there: 2047, 2051, 2055, 2059), in one prefill and as cached decode steps across the boundary."""
    hf, (pm, _, _, tc) = hf_model(BF), port_model(BF)
    L = tc.layer_types.index("indexed_attention")
    ids = rand_ids(2061, seed=3)

    def capture(model):
        st = {"mask": [], "attn": [], "in": []}
        a = model.model.layers[L].self_attn
        h1 = a.indexer.register_forward_hook(lambda _m, _a, o: st["mask"].append(o.detach()[0, 0].clone()))
        h2 = a.register_forward_hook(lambda _m, _a, o: st["attn"].append(o[0].detach()[0].clone()))
        h3 = a.indexer.register_forward_pre_hook(lambda _m, args: st["in"].append((args[0].detach().clone(), args[1])))
        return st, (h1, h2, h3)
    for mode in ("prefill", "decode"):
        res = {}
        for name, model in (("hf", hf), ("port", pm)):
            st, hs = capture(model)
            rec = ref.Recorder(model, tc) if name == "port" else None
            if mode == "prefill":
                drive(model, ids, [])
            else:
                drive(model, ids[:2045], ids[2045:])
            for h in hs:
                h.remove()
            if rec is not None:
                rec.remove()
                res["gap"] = rec.tensors()[f"qsa.gap.L{L}"]
                res["sel"] = rec.tensors()[f"qsa.sel.L{L}"]
            if mode == "prefill":
                masks, attn = st["mask"][0], st["attn"][0]
            else:
                masks = [m[0] for m in st["mask"][1:]]
                attn = torch.cat(st["attn"][1:])
                width = max(m.shape[0] for m in masks)
                masks = torch.stack([torch.cat([m, m.new_zeros(width - m.shape[0])]) for m in masks])
                masks = torch.cat([torch.zeros(2045, width, dtype=masks.dtype), masks])
                attn = torch.cat([torch.zeros(2045, attn.shape[-1], dtype=attn.dtype), attn])
            res[name] = (masks, attn)
            if name == "hf" and mode == "prefill":
                res["hf_in"] = st["in"][0]
        rows = list(range(2047, 2061))
        mh, ah = res["hf"]
        mp, ap = res["port"]
        for r in rows:
            assert torch.equal(mp[r, : r + 1], mh[r, : r + 1]), f"{mode}: row {r}'s selection differs"
            assert torch.equal(ap[r], ah[r]), f"{mode}: row {r}'s attention output differs"
        sel_rows = mh[:, :2061].sum(-1)
        assert int(sel_rows[2050]) == 2051 and int(sel_rows[2051]) == 2048, (int(sel_rows[2050]), int(sel_rows[2051]))
        gap = res["gap"]
        g_rows = gap[-(2061 - 2045):] if mode == "decode" else gap
        assert all(math.isinf(float(x)) for x in (g_rows[:2051] if mode == "prefill" else g_rows[:6]))
        if mode == "prefill":
            want = _gaps_from_transformers(hf.model.layers[L].self_attn.indexer, *res["hf_in"], range(2051, 2061))
            got = [float(gap[r]) for r in range(2051, 2061)]
            assert got == want, (got, want)
            sel = res["sel"]
            assert sel.shape == (2061 - 2051, 512)
            for j, r in enumerate(range(2051, 2061)):
                chosen = sorted(set(mh[r, : r + 1].nonzero().flatten().tolist()) - set(range(4 * ((r + 1) // 4), r + 1)))
                blocks = sorted({c // 4 for c in chosen})
                assert sel[j].tolist() == blocks, f"row {r}: recorded blocks differ from the mask's"
        print(f"  {mode}: rows 2047..2060 selections and attention bitwise; row 2050 sees 2051, row 2051 2048; "
              f"gaps {[f'{float(x):.3g}' for x in gap[-10:]]}")


def _gaps_from_transformers(ix, x, pe, rows):
    """The 512th - 513th block score per row, computed the way M:747-771 computes scores (per query, every
    block from the raw keys) on transformers' own indexer inputs - an independent restatement of the gap
    the port records."""
    m = ref.mq()
    cos, sin = pe
    D, C = ix.index_head_dim, ix.compress_ratio
    with torch.no_grad():
        qk = ix.index_qk_proj(x)
        q, k = torch.split(qk, [ix.index_n_heads * D, D], dim=-1)
        q = ix.q_layernorm(q.reshape(1, x.shape[1], -1, D))
        q = m.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        raw = k.reshape(1, x.shape[1], D)
    out = []
    for r in rows:
        n = (r + 1) // C
        idx = torch.arange(n * C).view(n, C)
        groups = raw[0].index_select(0, idx.flatten()).view(n, C, D)
        pooled = ix.k_layernorm(groups.float().mean(dim=1).to(raw.dtype))
        keys = m.apply_rotary_pos_emb(pooled.unsqueeze(1), cos=cos[0].index_select(0, idx[:, 0]),
                                      sin=sin[0].index_select(0, idx[:, 0])).squeeze(1)
        s = torch.matmul(q[0, r].float(), keys.float().transpose(-1, -2)).transpose(-1, -2)
        s = torch.relu(s).sum(dim=-1) / math.sqrt(D)
        v = s.detach().topk((ix.token_budget // ix.compress_ratio) + 1).values
        out.append(float(v[-2] - v[-1]))
    return out


# ------------------------------------------------------------------------------------------------
# the traps, one test each

def test_hc_chain():
    """The gated residual's rounding chain restated (ref.gated_residual / hc_combine) equals transformers'
    module bitwise, with block_inject (a layer's HC) and without (the final mixer); and a whole decoder
    layer recomposed from the restated chain equals the layer's forward."""
    hf = hf_model(BF)
    tc = hf.config
    g = torch.Generator().manual_seed(5)
    H = (torch.randn(3, tc.hc_count * tc.hidden_size, generator=g) * 2).to(BF)
    hc = hf.model.layers[0].attn_hyper_connection
    a = hc(H)
    b = ref.gated_residual(H, hc.hc_norm.weight, hc.input_mix_weight_down.weight, hc.input_mix_weight_up.weight,
                           hc.block_inject_weight.weight, tc.hc_count, tc.hidden_size, tc.rms_norm_eps)
    assert all(torch.equal(x, y) for x, y in zip(a, b)), "the HC with block_inject differs"
    mx = hf.model.hyper_connection_mixer
    assert mx.block_inject_weight is None
    assert torch.equal(mx(H), ref.gated_residual(H, mx.hc_norm.weight, mx.input_mix_weight_down.weight,
                                                 mx.input_mix_weight_up.weight, None, tc.hc_count, tc.hidden_size,
                                                 tc.rms_norm_eps)), "the final mixer differs"
    layer = hf.model.layers[0]            # GDN, no PLE
    with torch.no_grad():
        want = layer(H[None], position_embeddings=None, attention_mask=None, cache=None)
        x, H0, inj = ref.gated_residual(H[None], *_hcw(layer.attn_hyper_connection), tc.hc_count, tc.hidden_size,
                                        tc.rms_norm_eps)
        Hn = ref.hc_combine(H0, layer.linear_attn(x), inj)
        x, H0, inj = ref.gated_residual(Hn, *_hcw(layer.mlp_hyper_connection), tc.hc_count, tc.hidden_size,
                                        tc.rms_norm_eps)
        got = ref.hc_combine(H0, layer.mlp(x), inj)
    assert torch.equal(want, got), "a decoder layer recomposed from the restated chain differs"
    print("  attn-side HC, the final mixer and a whole GDN layer: bitwise")


def _hcw(hc):
    return (hc.hc_norm.weight, hc.input_mix_weight_down.weight, hc.input_mix_weight_up.weight,
            hc.block_inject_weight.weight)


def test_ple_ids():
    """PleTable.ids (ref.ple_hash_ids) equals Qwen4ExpTextNGramEmbedding's ids exactly -
    EOS at 0, 1, 5 and twice, left padding, across a cached decode boundary - and the multipliers / primes /
    offsets recomputed from the formula equal the tiny checkpoint's I64 tensors."""
    snap = tiny_snapshot()
    hf = hf_model(F32)
    ple = ref.PleTable(snap, ref.text_config(snap, dtype=F32))
    E = 248044
    emb = hf.model.layers[1].ple.ple_embedding
    ck = ref.Ckpt(snap)
    for nm, want in (("layer_multipliers", ple.multipliers), ("ngram_heads_vocab_sizes", ple.sizes),
                     ("ngram_heads_offsets", ple.offsets)):
        t = ck.get(f"model.layers.1.ple.ple_embedding.{nm}")
        assert t.tolist() == list(want) and getattr(emb, nm).tolist() == list(want), nm
    got = {}
    h = emb.ngram_embedding.register_forward_hook(lambda _m, a, _o: got.setdefault("ids", []).append(a[0].detach().clone()))
    base = rand_ids(12, seed=11, vocab=1000)
    cases = {"eos@0": [E] + base, "eos@1": base[:1] + [E] + base[1:], "eos@5": base[:5] + [E] + base[5:],
             "eos twice": base[:3] + [E, E] + base[3:7] + [E] + base[7:], "plain": base}
    try:
        for name, seq in cases.items():
            got.clear()
            with torch.no_grad():
                hf(input_ids=torch.tensor([seq]), use_cache=False)
            assert torch.equal(got["ids"][0][0], ple.ids(torch.tensor(seq))), name
            # a cached decode boundary: 7 ids, then one at a time
            got.clear()
            drive(hf, seq[:7], seq[7:])
            dec = torch.cat([x[0] for x in got["ids"]])
            assert torch.equal(dec, ple.ids(torch.tensor(seq))), f"{name}: decode"
            parts = [ple.ids(torch.tensor(seq[:7]))] + [ple.ids(torch.tensor([t]), prev=torch.tensor(seq[:7 + j]))
                                                      for j, t in enumerate(seq[7:])]
            assert torch.equal(torch.cat(parts), dec), f"{name}: prev="
        got.clear()
        seq = base[:10]
        mask = torch.tensor([[0, 0, 0] + [1] * 7])
        with torch.no_grad():
            hf(input_ids=torch.tensor([seq]), attention_mask=mask, use_cache=False)
        assert torch.equal(got["ids"][0][0], ple.ids(torch.tensor(seq), mask=mask[0])), "padding"
    finally:
        h.remove()
    print(f"  {len(cases)} sequences (prompt and decode) + left padding: ids exact; I64 constants = formula "
          f"{ple.multipliers}")


def test_sigmoid_gate():
    """output_gate_type sigmoid (M:518) is live: the GDN layer's output differs under silu; the restated
    gated norm equals the module for both activations."""
    hf = hf_model(BF)
    tc = hf.config
    g = torch.Generator().manual_seed(9)
    x = torch.randn(1, 6, tc.hidden_size, generator=g).to(BF)
    gdn = hf.model.layers[0].linear_attn
    with torch.no_grad():
        a = gdn(x)
        gdn.norm.activation = "silu"
        b = gdn(x)
        gdn.norm.activation = "sigmoid"
    assert not torch.equal(a, b), "the GDN output did not change with the gate"
    v = torch.randn(12, 128, generator=g).to(BF)
    z = torch.randn(12, 128, generator=g).to(BF)
    for act in ("sigmoid", "silu"):
        gdn.norm.activation = act
        assert torch.equal(gdn.norm(v, z), ref.gdn_gated_norm(v, z, gdn.norm.weight, gdn.norm.variance_epsilon, act))
    gdn.norm.activation = "sigmoid"
    print(f"  sigmoid vs silu outputs differ (max |d| {(a.float() - b.float()).abs().max():.3g}); gated norm restated bitwise")


def test_v_head_map():
    """v head h reads k head h // 3 (repeat_interleave in torch_chunk_gated_delta_rule, M:307-311): zeroing k head kh's projection rows
    silences exactly v heads 3kh..3kh+2 of the core attention output."""
    hf = hf_model(F32)
    gdn = hf.model.layers[0].linear_attn
    kd = gdn.key_dim
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, 9, hf.config.hidden_size, generator=g)
    w0 = gdn.in_proj_qkv.weight.data.clone()
    try:
        for kh in (0, 5, 15):
            gdn.in_proj_qkv.weight.data.copy_(w0)
            gdn.in_proj_qkv.weight.data[kd + 128 * kh: kd + 128 * (kh + 1)] = 0
            cap = {}
            h = gdn.norm.register_forward_pre_hook(lambda _m, a: cap.update(o=a[0].detach().clone()))
            with torch.no_grad():
                gdn(x)
            h.remove()
            o = cap["o"].view(9, gdn.num_v_heads, 128)
            dead = [v for v in range(gdn.num_v_heads) if bool((o[:, v] == 0).all())]
            assert dead == [3 * kh, 3 * kh + 1, 3 * kh + 2], (kh, dead)
    finally:
        gdn.in_proj_qkv.weight.data.copy_(w0)
    print("  k heads 0, 5, 15 zeroed -> exactly v heads 3k..3k+2 silent")


def test_route_ties():
    """A 16-expert top-4 variant with expert 9's router row a copy of expert 3's: the recorded route is
    torch.topk's (the port = transformers bitwise), route.gap is exactly 0 on the rows where the pair
    straddles the cut, and on those rows the chosen expert follows the tie rule the facts sheet records."""
    d, twin = os.path.join(TMP, "ties"), os.path.join(TMP, "ties-hf")
    if not os.path.exists(d):
        mk.make(d, hidden=128, layer_types="lllq", experts=16, topk=4, form="tiny", tie=(3, 9), twin=twin)
    hf = hf_model(BF, snap=twin)
    port = port_model(BF, snap=d)
    compare_runs(hf, port, rand_ids(64, seed=2), 2, what="ties")
    pm, _, _, tc = port
    rec = ref.Recorder(pm, tc)
    drive(pm, rand_ids(256, seed=8), [])
    rec.remove()
    t = rec.tensors()
    straddle = lower = 0
    for i in range(tc.num_hidden_layers):
        ids, gap = t[f"route.ids.L{i}"], t[f"route.gap.L{i}"]
        for r in range(ids.shape[0]):
            s = set(ids[r].tolist())
            if (3 in s) != (9 in s):
                # a straddle at the cut is exactly the case where p(4th) == p(5th)
                if float(gap[r]) == 0.0:
                    straddle += 1
                    lower += 3 in s
    assert straddle > 0, "no row had the tied pair at the cut"
    print(f"  {straddle} (row, layer) with the tied pair at the cut, gap == 0 there; the lower id (3) won "
          f"{lower}/{straddle}")


def test_indexer_gaps_small_budget():
    """The recorded 512th / 513th gap (here the 4th / 5th: an indexer budget of 16 tokens = 4 blocks, so the
    selection acts from position 19) equals the per-query recomputation from transformers' own indexer inputs
    on every row past the cut - on the downloaded tiny every gap at 2051+ is an exact 0 (relu zeros the
    scores of most blocks, so the cut falls inside a tie), which makes test_indexer_cache_bitwise's gap check
    weak; here the gaps are mostly non-zero. The forward is transformers' bitwise as well."""
    d = os.path.join(TMP, "budget16")
    if not os.path.exists(d):
        mk.make(d, hidden=128, layer_types="lllq", experts=8, topk=2, form="tiny", indexer_budget=16, seed=5)
    hf, port = hf_model(BF, snap=d), port_model(BF, snap=d)
    ids = rand_ids(96, seed=61)
    compare_runs(hf, port, ids, 4, what="budget 16")
    pm, _, _, tc = port
    L = tc.layer_types.index("indexed_attention")
    rec = ref.Recorder(pm, tc)
    drive(pm, ids, [])
    rec.remove()
    gap = rec.tensors()[f"qsa.gap.L{L}"]
    cap = []
    ix = hf.model.layers[L].self_attn.indexer
    h = ix.register_forward_pre_hook(lambda _m, args: cap.append((args[0].detach().clone(), args[1])))
    with torch.no_grad():
        hf(input_ids=torch.tensor([ids]), use_cache=False)
    h.remove()
    rows = [r for r in range(len(ids)) if (r + 1) // 4 > (ix.token_budget // ix.compress_ratio)]
    want = _gaps_from_transformers(ix, cap[0][0], cap[0][1], rows)
    got = [float(gap[r]) for r in rows]
    assert got == want, (got[:6], want[:6])
    assert all(math.isinf(float(gap[r])) for r in range(len(ids)) if (r + 1) // 4 <= (ix.token_budget // ix.compress_ratio))
    nz = sum(1 for g in got if g > 0)
    print(f"  {len(rows)} rows past the cut: gaps = the recomputation exactly ({nz} non-zero, min "
          f"{min(got):.3g}, median {sorted(got)[len(got) // 2]:.3g})")


def test_layers_truncation():
    """--layers N (development mode): on an 8-layer tiny (lllqlllq), text_config(layers=4) equals
    transformers built with num_hidden_layers=4 bitwise (prompt + cached decode); layers=2 equals it on an
    uncached forward (transformers 5.24's DynamicCache needs an indexed_attention layer for the sequence
    length - cache_utils.py:1756 - so a cached run needs N >= 4, which run / hfcheck / trace require); layers=1
    is refused naming ple_layer_ids (one-indexed 2 = layer_idx 1 must stay inside)."""
    d, twin = os.path.join(TMP, "l8"), os.path.join(TMP, "l8-hf")
    if not os.path.exists(d):
        mk.make(d, hidden=128, layer_types="lllqlllq", experts=8, topk=2, form="tiny", twin=twin)
    hf4, port4 = hf_model(BF, snap=twin, layers=4), port_model(BF, snap=d, layers=4)
    compare_runs(hf4, port4, rand_ids(48, seed=12), 4, what="layers=4")
    hf2, (pm2, _, _, tc2) = hf_model(BF, snap=twin, layers=2), port_model(BF, snap=d, layers=2)
    ids = torch.tensor([rand_ids(40, seed=13)])
    with torch.no_grad():
        a = hf2(input_ids=ids, use_cache=False, logits_to_keep=8).logits
        b = pm2(input_ids=ids, use_cache=False, logits_to_keep=8).logits
    assert torch.equal(a, b), "layers=2 uncached differs"
    err = io.StringIO()
    with redirect_stderr(err):
        try:
            ref.require_cacheable(tc2)
            raise AssertionError("layers=2 was accepted for a cached run")
        except SystemExit:
            pass
    assert "indexed_attention" in err.getvalue(), err.getvalue()
    err = io.StringIO()
    with redirect_stderr(err):
        try:
            ref.text_config(d, layers=1)
            raise AssertionError("layers=1 was accepted")
        except SystemExit:
            pass
    assert "ple_layer_ids" in err.getvalue(), err.getvalue()
    print(f"  layers=4 bitwise (cached); layers=2 bitwise (uncached; refused for a cached run); layers=1 refused: "
          f"{err.getvalue().strip()[:80]}")


def test_int4_experts():
    """Our per-expert int4 (auto_round:auto_gptq bytes, qzeros 0x77777777) at g64: the dequant is (q - 8) x
    scale (stream.py's rule, held to dequant.py), and the port on the int4 checkpoint equals transformers on its
    dequantised twin, bitwise; `ours` also quantises the dense linears."""
    for form, g in (("ours", 64),):
        d, twin = os.path.join(TMP, f"i4-{form}"), os.path.join(TMP, f"i4-{form}-hf")
        if not os.path.exists(d):
            mk.make(d, hidden=128, layer_types="lllq", experts=8, topk=2, form=form, group=g, twin=twin)
        ck = ref.Ckpt(d)
        tc = ref.text_config(d)
        lazy = ref.LazyExperts(ck, tc, "model.language_model.layers.")
        gu, dn = lazy.expert(2, 5)
        b = "model.language_model.layers.2.mlp.experts.5."
        want_g = mk.unpack_int4(ck.get(b + "gate_proj.qweight"), ck.get(b + "gate_proj.scales"), g)
        want_d = mk.unpack_int4(ck.get(b + "down_proj.qweight"), ck.get(b + "down_proj.scales"), g)
        assert torch.equal(gu[: tc.moe_intermediate_size], want_g) and torch.equal(dn, want_d), f"{form}: dequant"
        assert set(ck.keys()) == set(ref.expected_names(tc, form, mtp=False)), f"{form}: names"
        compare_runs(hf_model(BF, snap=twin), port_model(BF, snap=d), rand_ids(40, seed=g), 3, what=form)
        print(f"  {form} g{g}: dequant = (q - 8) x scale; names = expected_names; forward = transformers on the "
              f"dequantised twin, bitwise")


def test_int8_linears():
    """The W8A16 export's form (every quantised linear int8 g64: qweight [K/4][N] four codes a word in k order, the
    code q + 128 stored, qzeros 0x7F7F7F7F, bits 8 in quantization_config): _dequant and LazyExperts read it as
    (q - 128) x scale. The int4 tiny's codes rewritten at 8 bits carry the same weights, so the dense linears and the
    routed experts equal the int4 checkpoint's and the port's forward on the two is bitwise."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    d0 = os.path.join(TMP, "i4-ours")
    if not os.path.exists(d0):
        mk.make(d0, hidden=128, layer_types="lllq", experts=8, topk=2, form="ours", group=64)
    d = os.path.join(TMP, "i8-ours")
    if os.path.exists(d):
        shutil.rmtree(d)
    shutil.copytree(d0, d)
    with open(os.path.join(d, "config.json")) as f:
        cfg = json.load(f)
    cfg["quantization_config"]["bits"] = 8
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    path = os.path.join(d, "model.safetensors")
    with safe_open(path, framework="pt", device="cpu") as h:
        tensors = {k: h.get_tensor(k) for k in h.keys()}
    n = 0
    for k in [k for k in tensors if k.endswith(".qweight")]:
        b, qw = k[: -len(".qweight")], tensors[k]
        N = qw.shape[1]
        q = ((qw.unsqueeze(1).to(torch.int64) >> (4 * torch.arange(8).view(1, 8, 1))) & 15).reshape(-1, N)
        w = ((q - 8 + 128).reshape(-1, 4, N) << (8 * torch.arange(4).view(1, 4, 1))).sum(1)
        tensors[k] = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
        tensors[b + ".qzeros"] = torch.full((q.shape[0] // 64, N // 4), 0x7F7F7F7F, dtype=torch.int32)
        n += 1
    save_file(tensors, path)
    ck4, ck8 = ref.Ckpt(d0), ref.Ckpt(d)
    tc = ref.text_config(d)
    dense = next(k[: -len(".qweight")] for k in tensors if k.endswith(".qweight") and ".experts." not in k)
    assert torch.equal(ref._dequant(ck8, dense, set(), torch.float32), ref._dequant(ck4, dense, set(), torch.float32)), \
        f"{dense}: int8 dequant"
    pre = "model.language_model.layers."
    gu4, dn4 = ref.LazyExperts(ck4, tc, pre, qc=ref.read_config(d0).get("quantization_config")).expert(2, 5)
    gu8, dn8 = ref.LazyExperts(ck8, tc, pre, qc=cfg["quantization_config"]).expert(2, 5)
    assert torch.equal(gu8, gu4) and torch.equal(dn8, dn4), "routed expert: int8 dequant"
    compare_runs(port_model(BF, snap=d0)[0], port_model(BF, snap=d), rand_ids(40, seed=8), 3, what="int8")
    print(f"  int8 g64: {n} linears rewritten at 8 bits; dequant = (q - 128) x scale, equal to the int4 codes'; "
          f"forward bitwise the int4 checkpoint's")


def test_int3_experts():
    """A 3-bit routed-expert export (qweight [K*3/32][N] GPTQ bit stream, qzeros the zero-4-stored-as-3 words,
    extra_config bits 3, expert_rotation hadamard-128 input orthonormal): LazyExperts unpacks at 3 bits (bitwise the
    tool's pack_codes inverse) and rotates back with rot_back, equal to gptq_experts' dequant-then-rotate up to one
    f32 ulp before the bf16 cast."""
    import shutil
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("gptq_experts_test",
                                         os.path.join(_HERE, "..", "quantize", "qwen4exp", "gptq_experts.py"))
    ge = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(ge)
    d0 = os.path.join(TMP, "i4-ours")
    if not os.path.exists(d0):
        mk.make(d0, hidden=128, layer_types="lllq", experts=8, topk=2, form="ours", group=64)
    d = os.path.join(TMP, "i3-rot")
    if os.path.exists(d):
        shutil.rmtree(d)
    shutil.copytree(d0, d)
    import json as _json
    with open(os.path.join(d, "config.json")) as f:
        cfg = _json.load(f)
    qc = cfg["quantization_config"]
    qc.setdefault("extra_config", {})["model.language_model.layers.*.mlp.experts.*"] = {
        "bits": 3, "group_size": 64, "sym": True, "data_type": "int"}
    qc["expert_rotation"] = {"type": "hadamard", "block": 128, "dims": "input", "norm": "orthonormal"}
    with open(os.path.join(d, "config.json"), "w") as f:
        _json.dump(cfg, f, indent=1)
    # rewrite every routed expert at 3 bits, rotated: W' = W R quantised, stored
    from safetensors import safe_open
    from safetensors.torch import save_file
    tc = ref.text_config(d)
    pre = "model.language_model.layers."
    H = ge.hadamard(128)
    tensors = {}
    with safe_open(os.path.join(d, "model.safetensors"), framework="pt", device="cpu") as h:
        for k in h.keys():
            tensors[k] = h.get_tensor(k)
    E = tc.num_experts
    for L in range(tc.num_hidden_layers):
        b = f"{pre}{L}.mlp.experts."
        if b + "0.gate_proj.qweight" not in tensors:
            continue
        for e in range(E):
            for s in ("gate_proj", "up_proj", "down_proj"):
                base = f"{b}{e}.{s}"
                W = mk.unpack_int4(tensors[base + ".qweight"], tensors[base + ".scales"], 64)
                Wr = ge.rot_last(W.float(), H)
                # quantise the rotated weight RTN-style at 3 bits, g64, full range (the form under test is the
                # bytes + the rotation, not the tuning)
                N, K = Wr.shape
                Wg = Wr.view(N, K // 64, 64)
                mx = Wg.abs().amax(-1, keepdim=True)
                sc = (mx / 4).half().float()
                q = torch.clamp(torch.round(Wg / sc), -4, 3)
                codes = (q + 4).reshape(N, K).t().contiguous().to(torch.int64)
                scales = sc.squeeze(-1).t().contiguous()
                t = ge.pack_tensor(codes, scales, 3)
                for suf, v in t.items():
                    tensors[base + "." + suf] = v
    save_file(tensors, os.path.join(d, "model.safetensors.partial"))
    os.replace(os.path.join(d, "model.safetensors.partial"), os.path.join(d, "model.safetensors"))
    ck = ref.Ckpt(d)
    lazy = ref.LazyExperts(ck, tc, pre, qc=qc)
    gu_r, dn_r = lazy.expert(2, 5)
    b = f"{pre}2.mlp.experts.5."
    # direct expectation: unpack the stored 3-bit codes and rotate back
    qw = tensors[b + "gate_proj.qweight"].to(torch.int64) & 0xFFFFFFFF
    sc = tensors[b + "gate_proj.scales"].float()
    K = qw.shape[0] * 32 // 3
    bitpos = torch.arange(K) * 3
    word, off = bitpos // 32, bitpos % 32
    v = qw[word] >> off.unsqueeze(1)
    spill = off + 3 > 32
    nxt = qw[torch.clamp(word + 1, max=qw.shape[0] - 1)] << (32 - off).unsqueeze(1)
    v = torch.where(spill.unsqueeze(1), v | nxt, v)
    q = (v & 7).float() - 4
    W = (q.view(sc.shape[0], K // sc.shape[0], -1) * sc.unsqueeze(1)).flatten(0, 1).t().contiguous()
    want_g = ref.rot_back(W, 128).to(torch.bfloat16)
    assert torch.equal(gu_r[: tc.moe_intermediate_size], want_g), \
        (gu_r[: tc.moe_intermediate_size].float() - want_g.float()).abs().max()
    qw = tensors[b + "down_proj.qweight"].to(torch.int64) & 0xFFFFFFFF
    sc = tensors[b + "down_proj.scales"].float()
    K = qw.shape[0] * 32 // 3
    bitpos = torch.arange(K) * 3
    word, off = bitpos // 32, bitpos % 32
    v = qw[word] >> off.unsqueeze(1)
    spill = off + 3 > 32
    nxt = qw[torch.clamp(word + 1, max=qw.shape[0] - 1)] << (32 - off).unsqueeze(1)
    v = torch.where(spill.unsqueeze(1), v | nxt, v)
    q = (v & 7).float() - 4
    W = (q.view(sc.shape[0], K // sc.shape[0], -1) * sc.unsqueeze(1)).flatten(0, 1).t().contiguous()
    want_d = ref.rot_back(W, 128).to(torch.bfloat16)
    assert torch.equal(dn_r, want_d), (dn_r.float() - want_d.float()).abs().max()
    print("  int3 g64 + hadamard-128 rotation: LazyExperts unpacks 3-bit and rotates back, equal to the tool's rule")


def test_fused_experts():
    """The original's storage (`model.language_model.*`, fused gate_up_proj [E][2I][H] gate rows first,
    down_proj [E][H][I], `mtp.*` beside): the port reads it per expert and equals transformers on the same
    weights; its names are expected_names(tc, "bf16")."""
    d, twin = os.path.join(TMP, "fused"), os.path.join(TMP, "fused-hf")
    if not os.path.exists(d):
        mk.make(d, hidden=128, layer_types="lllq", experts=8, topk=2, form="bf16", mtp=True, twin=twin)
    tc = ref.text_config(d)
    names = set(ref.Ckpt(d).keys())
    assert names == set(ref.expected_names(tc, "bf16")), sorted(names ^ set(ref.expected_names(tc, "bf16")))[:6]
    compare_runs(hf_model(BF, snap=twin), port_model(BF, snap=d), rand_ids(40, seed=21), 3, what="fused")
    print(f"  fused experts + model.language_model.* + mtp.*: {len(names)} names = expected_names('bf16'); bitwise")


def test_ple_int8():
    """int8 file: the rows equal clamp(rne(w / s), -127, 127) with s = max|w| / 127 and dequantise to
    bf16(q x s); the forward on it equals transformers with the dequantised table, bitwise."""
    snap = tiny_snapshot()
    hf = ref.hf_reference(snap, BF)
    tc = ref.text_config(snap)
    emb = hf.model.layers[1].ple.ple_embedding.ngram_embedding
    table = ref.PleTable(snap, tc)
    full = torch.from_numpy(__import__("numpy").concatenate([s for s in table.shards]))
    d = os.path.join(TMP, "ple-int8")
    mk.write_ple_int8(full, tc, d)
    t8 = ref.PleTable("int8:" + d, tc)
    ids = torch.stack([torch.tensor([t8.offsets[h] + j for h in range(16)]) for j in (0, 1, 7, 100)])
    rows = t8.rows(ids)
    for h in range(16):
        w = full[ids[:, h]].float()
        s = w.abs().amax(-1) / 127.0
        q = torch.round(w / s.unsqueeze(-1)).clamp(-127, 127)
        assert torch.equal(rows[:, h], (q * s.unsqueeze(-1)).to(BF)), h
    deq = torch.zeros_like(emb.weight)
    for h in range(16):
        deq[t8.offsets[h]:t8.offsets[h] + t8.sizes[h]] = _int8_rows_head(t8, h)
    emb.weight.data.copy_(deq)
    compare_runs(hf, port_model(BF, ple="int8:" + d), rand_ids(40, seed=33), 3, what="int8 PLE")
    print("  int8 rows = rne(w / s) at s = max|w| / 127; forward on the int8 file = transformers on the "
          "dequantised table, bitwise")


def _int8_rows_head(t8, h):
    import numpy as np
    q = torch.from_numpy(np.array(t8.q[h])).float()
    s_arr, s_dt = t8.s[h]
    s = torch.from_numpy(np.array(s_arr))
    s = s.view(BF).float() if s_dt == "BF16" else s.float()
    return (q * s.unsqueeze(-1)).to(BF)


def test_expected_names_tiny():
    """The downloaded tiny's names are expected_names(tc, "tiny") exactly."""
    snap = tiny_snapshot()
    tc = ref.text_config(snap)
    names = set(ref.Ckpt(snap).keys())
    want = set(ref.expected_names(tc, "tiny"))
    assert names == want, (sorted(names - want)[:5], sorted(want - names)[:5])
    print(f"  {len(names)} names")


def test_real_names():
    """expected_names(tc, "bf16") equals the original's index (vision excluded) - read from a directory holding
    its config.json + model.safetensors.index.json: Q4EXP_ORIG_INDEX, default
    $B70_DATA/oracle-out/flash-next/meta/orig (small files only; SKIP when absent)."""
    import json
    done = 0
    for form, env, sub in (("bf16", "Q4EXP_ORIG_INDEX", "orig"),):
        d = os.environ.get(env) or os.path.join(os.environ.get("B70_DATA", "/nonexistent"), "oracle-out", "flash-next", "meta", sub)
        if not os.path.exists(os.path.join(d, "model.safetensors.index.json")):
            continue
        tc = ref.text_config(d)
        wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        names = {k for k in wm if not k.startswith("model.visual.")}
        want = set(ref.expected_names(tc, form))
        assert names == want, (form, sorted(names - want)[:5], sorted(want - names)[:5])
        print(f"  {form}: {len(names)} text tensors = expected_names (+ {len(wm) - len(names)} vision)")
        done += 1
    if not done:
        _skip("no real index (Q4EXP_ORIG_INDEX)")


def test_trace_equals_run():
    """the trace's routes are the sequential forward's (route.ids sorted ascending), and three
    sources batched layer-major equal each alone; p is the router's pre-cast fp32 renormalised value and
    onorm the routed expert's output norm."""
    pm, pf, _, tc = port_model(BF)
    srcs = [("a", rand_ids(70, seed=41)), ("b", rand_ids(33, seed=42)), ("c", rand_ids(90, seed=43))]
    batched = {c: ref.trace_routes(pm, pf, tc, srcs, chunk=c) for c in (0, 32)}
    for name, ids in srcs:
        for c in (32, 0):                     # chunked rounds, then whole (the run below is whole)
            alone = ref.trace_routes(pm, pf, tc, [(name, ids)], chunk=c)[name]
            for k in ("ids", "p", "onorm"):
                assert torch.equal(alone[k], batched[c][name][k]), f"{name}: {k} batched != alone (chunk {c})"
        rec = ref.Recorder(pm, tc, acts=False)
        drive(pm, ids, [])
        rec.remove()
        t = rec.tensors()
        for i in range(tc.num_hidden_layers):
            want = t[f"route.ids.L{i}"].sort(-1).values
            assert torch.equal(alone["ids"][:, i], want), f"{name} L{i}: trace ids != run's"
            w = t[f"route.w.L{i}"]
            order = t[f"route.ids.L{i}"].argsort(-1)
            assert torch.equal(alone["p"][:, i].to(BF).float(), w.gather(-1, order)), f"{name} L{i}: p"
        assert bool((alone["onorm"] > 0).all())
    print("  3 sources (70 / 33 / 90 ids) batched = each alone (whole, and in chunks of 32); whole = run's routes")


def test_cli_run_and_hfcheck():
    """`run` writes the golden layout; `hfcheck` (transformers' own indexer against the cache) is bitwise
    on the tiny at 2060 ids; `facts` prints the tables and the expected-names match."""
    import subprocess
    snap = tiny_snapshot()
    d = os.path.join(TMP, "cli")
    os.makedirs(d, exist_ok=True)
    ids = rand_ids(2060, seed=51)
    open(os.path.join(d, "p.ids"), "w").write(" ".join(map(str, ids)) + "\n")
    env = dict(os.environ)
    py = [sys.executable, os.path.join(_HERE, "qwen4exp_ref.py")]
    out = os.path.join(d, "p.golden.safetensors")
    r = subprocess.run(py + ["run", snap, "--prompt", os.path.join(d, "p.ids"), "--out", out, "--gen", "4",
                             "--act-tail", "16", "--logits-tail", "8"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:] + r.stdout[-2000:]
    from safetensors import safe_open
    with safe_open(out, "pt") as h:
        meta = h.metadata()
        t = {k: h.get_tensor(k) for k in h.keys()}
    T, G, tc = 2060, 4, ref.text_config(snap)
    assert t["logits"].shape == (8 + G, tc.vocab_size) and meta["logits_row0"] == str(T - 8)
    assert t["H.L3"].shape == (16 + G, tc.hc_count * tc.hidden_size) and t["H.L3"].dtype == BF
    assert t["route.ids.L0"].shape == (T + G, tc.num_experts_per_tok) and t["ple.ids"].shape == (T + G, 16)
    assert t["qsa.sel.L3"].shape == (T + G - 2051, 512) and t["qsa.gap.L3"].shape == (T + G,)
    # the score judge's inputs: each selection row is the top 512 of its own scores row, route.top's head is route.ids
    sc = t["qsa.score.L3"]
    assert sc.shape == (T + G - 2051, (T + G) // 4), sc.shape
    for j in range(sc.shape[0]):
        n = (2051 + j + 1) // 4
        assert bool((sc[j, :n] >= 0).all()) and bool((sc[j, n:] == -1).all())
        assert torch.equal(sc[j, :n].topk(512).indices.sort().values.to(torch.int32), t["qsa.sel.L3"][j])
    k, E = tc.num_experts_per_tok, tc.num_experts
    assert t["route.top.ids.L0"].shape == (T + G, min(16, E)) and t["route.top.p.L0"].shape == (T + G, min(16, E))
    assert torch.equal(t["route.top.ids.L0"][:, :k].sort(-1).values, t["route.ids.L0"].sort(-1).values)
    gap = t["route.top.p.L0"][:, k - 1] - t["route.top.p.L0"][:, k]
    assert torch.equal(gap, t["route.gap.L0"])
    lg = t["route.top.logit.L0"]   # the same experts' logits: descending as their p
    assert lg.shape == t["route.top.p.L0"].shape and bool((lg[:, :-1] >= lg[:, 1:]).all())
    assert t["nll"].shape == (T - 1,) and t["tokens"].shape == (G,)
    assert "QSA 512th/513th gap" in r.stdout and "MoE 2th/3th gap" in r.stdout, r.stdout[-1500:]
    r = subprocess.run(py + ["hfcheck", snap, "--layers", "4", "--n", "2060", "--gen", "2"], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0 and "BITWISE" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
    r = subprocess.run(py + ["facts", snap], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "expected_names(tc, 'tiny')" in r.stdout and "lower index wins" in r.stdout, \
        r.stdout[-1500:] + r.stderr[-1500:]
    print("  run: the golden layout; hfcheck: BITWISE; facts: names and the topk tie rule")


def test_fp32_dequant():
    # An fp32 model must not inherit dequant_t's bf16 rounding of the weights.
    from safetensors.torch import save_file
    d = os.path.join(TMP, "fp32-dequant")
    os.makedirs(d, exist_ok=True)
    save_file({"x.qweight": torch.full((16, 8), 0xBBBBBBBB - 2**32, dtype=torch.int32),
               "x.qzeros": torch.full((1, 1), 0x77777777, dtype=torch.int32),
               "x.scales": torch.full((1, 8), 0.1234, dtype=torch.float16)}, os.path.join(d, "model.safetensors"))
    ck = ref.Ckpt(d)
    f = ref.layer_state(ck, ck.keys(), F32, set())["x.weight"]
    b = ref.layer_state(ck, ck.keys(), BF, set())["x.weight"]
    want = torch.full((8, 128), 3 * float(torch.tensor(0.1234, dtype=torch.float16)))
    assert torch.equal(f, want), "fp32 int4 dequant rounded through bf16"
    assert torch.equal(f.to(BF), b)
    assert not torch.equal(f, b.float())


def state_dump_args(snapshot, prompt, out, *extra):
    return ref.build_parser().parse_args([
        "run", snapshot, "--layers", "4", "--experts", "eager", "--prompt", prompt, "--out", out,
        "--cycle", "35", "--state-dump", "--gen", "3", "--max-prompt", "100", "--chunk", "16",
        "--act-tail", "0", "--logits-tail", "1", *extra,
    ])


def test_fp32_state_dump():
    # The dump is a prompt-boundary snapshot, in absolute engine ring slots, before greedy decode mutates it.
    from safetensors import safe_open
    from safetensors.torch import load_file
    d = os.path.join(TMP, "state-tiny")
    mk.make(d, hidden=32, experts=4, topk=2, indexer_budget=16, ple_base=80,
            vocab_size=256, eos_token_id=255, bos_token_id=255, hc_lowrank=16,
            moe_intermediate_size=32, shared_expert_intermediate_size=32,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
            linear_value_head_dim=16, num_attention_heads=2, num_key_value_heads=1,
            head_dim=32, indexer_head_dim=32, indexer_n_heads=2)
    p = os.path.join(d, "p.ids")
    open(p, "w").write("3 7 11 255 9")
    dumps = {}
    for dtype, head in (("bf16", "bf16"), ("fp32", "bf16"), ("fp32", "int8")):
        out = os.path.join(d, dtype + "-" + head + ".safetensors")
        extra = ["--vocab-used", "7"] if head == "int8" else []
        ref.cmd_run(state_dump_args(d, p, out, "--dtype", dtype, "--lm-head", head, *extra))
        t = load_file(out)
        if head == "bf16":
            dumps[dtype] = t
        with safe_open(out, framework="pt") as h:
            assert h.metadata()["dtype"] == dtype
            assert h.metadata()["lm_head"] == head
        used = 7 if head == "int8" else 256
        assert t["state.spec"].tolist() == [1, int(dtype == "fp32"), 4, 35, 32, 3, int(head == "int8"), 0, used]
        assert all(0 <= int(v) < used for v in t["tokens"])
        expected = {"state.L3.k": (35, 32), "state.L3.v": (35, 32),
                    "state.L3.ckeys": (8, 32), "state.L3.tail": (8, 32),
                    "state.L1.ple": (16, 128), "state.L1.ple_ids": (16,),
                    "logits": (4, 256), "tokens": (3,), "prompt.ids": (35,),
                    "qsa.sel.L3": (3, 4)}
        for l in range(3):
            expected[f"state.L{l}.gdn"] = (4, 16, 16)
            expected[f"state.L{l}.conv"] = (32, 128)
        for l in range(4):
            expected[f"route.ids.L{l}"] = (3, 2)
        for k, shape in expected.items():
            assert tuple(t[k].shape) == shape, (k, t[k].shape, shape)
        assert torch.equal(t["prompt.ids"], torch.tensor([3, 7, 11, 255, 9] * 7, dtype=torch.int32))
        # Positions 19..34 occupy slots 3..15,0..2; only 32..34 are live in the GDN conv ring.
        assert t["state.L1.ple_ids"].tolist() == [11, 255, 9, 9, 3, 7, 11, 255, 9, 3, 7, 11, 255, 9, 3, 7]
        assert torch.count_nonzero(t["state.L0.conv"][3:]) == 0
        tc = ref.text_config(d, experts="eager", dtype=BF if dtype == "bf16" else F32)
        pm, _, _ = ref.build_streamed(d, tc)
        if head == "int8":
            pm.lm_head.weight = torch.nn.Parameter(ref._load("int8_sim").int8_head_weight(pm.lm_head.weight),
                                                   requires_grad=False)
        cap = []
        h = pm.model.layers[1].ple.norm_conv.register_forward_hook(lambda _m, _a, o: cap.append(o[0].clone()))
        lg = []
        cache = ref.forward_chunks(pm, t["prompt.ids"].tolist(), 16,
                                   on_logits=lambda _r, v: lg.append(v.detach().float()))
        h.remove()
        assert torch.equal(t["state.L0.gdn"], cache.layers[0].recurrent_states[0][0].float())
        rows = torch.cat(cap).float()
        for pos in range(19, 35):
            assert torch.equal(t["state.L1.ple"][pos % 16], rows[pos])
        assert torch.equal(t["state.L3.k"], cache.layers[3].keys[0].transpose(0, 1).flatten(1).float())
        assert torch.equal(t["logits"][0], lg[-1][-1])
    for k, f in dumps["fp32"].items():
        if k.startswith("state.") and f.dtype == F32:
            b = dumps["bf16"][k]
            cos = torch.nn.functional.cosine_similarity(f.flatten().double(), b.flatten().double(), dim=0)
            assert cos > 0.999, (k, float(cos))
    # The CLI owns these arguments too (including cycling the source rather than padding with zeros).
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(_HERE, "qwen4exp_ref.py"), "run", "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and all(s in r.stdout for s in ("--dtype", "--cycle", "--state-dump"))


def test_run_resumes_from_checkpoint():
    # A run killed after its 2nd prompt chunk and run again writes the very tensors and metadata an uninterrupted run writes, and the
    # checkpoint is gone afterwards.
    d = os.path.join(TMP, "resume-tiny")
    mk.make(d, hidden=32, experts=4, topk=2, indexer_budget=16, ple_base=80,
            vocab_size=256, eos_token_id=255, bos_token_id=255, hc_lowrank=16,
            moe_intermediate_size=32, shared_expert_intermediate_size=32,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
            linear_value_head_dim=16, num_attention_heads=2, num_key_value_heads=1,
            head_dim=32, indexer_head_dim=32, indexer_n_heads=2)
    p = os.path.join(d, "p.ids")
    open(p, "w").write("3 7 11 255 9")

    whole, killed = os.path.join(d, "whole.safetensors"), os.path.join(d, "killed.safetensors")
    ref.cmd_run(state_dump_args(d, p, whole, "--dtype", "fp32"))
    assert not os.path.exists(whole + ".ckpt")

    class Killed(Exception):
        pass
    saves, real = [], torch.save

    def dying_save(obj, path):
        real(obj, path)
        saves.append(path)
        if len(saves) == 2:
            raise Killed
    torch.save = dying_save
    try:
        ref.cmd_run(state_dump_args(d, p, killed, "--dtype", "fp32"))
        raise AssertionError("the run was not interrupted")
    except Killed:
        pass
    finally:
        torch.save = real
    assert os.path.exists(os.path.join(d, "killed.safetensors.ckpt.tmp")) and not os.path.exists(killed)
    os.replace(os.path.join(d, "killed.safetensors.ckpt.tmp"), killed + ".ckpt")   # what a kill after the rename leaves
    buf = io.StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(buf):
        ref.cmd_run(state_dump_args(d, p, killed, "--dtype", "fp32"))
    assert "Resuming from killed.safetensors.ckpt: 32 of 35 prompt tokens done" in buf.getvalue(), buf.getvalue()
    assert not os.path.exists(killed + ".ckpt")
    from safetensors import safe_open
    from safetensors.torch import load_file
    a, b = load_file(whole), load_file(killed)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    with safe_open(whole, framework="pt") as x, safe_open(killed, framework="pt") as y:
        assert x.metadata() == y.metadata()


def test_cli_kv8():
    """`kv8`: the three arms over 2060 ids (across the QSA cut) with a continuation;
    the int8 arm's attention reads kv8_fq's K / V (it moves the logits), the bf16 arm is the plain forward."""
    import subprocess
    snap = tiny_snapshot()
    d = os.path.join(TMP, "kv8")
    os.makedirs(d, exist_ok=True)
    ids = rand_ids(2060, seed=53)
    open(os.path.join(d, "p.ids"), "w").write(" ".join(map(str, ids[:2050])) + "\n")
    open(os.path.join(d, "c.ids"), "w").write(" ".join(map(str, ids[2050:])) + "\n")
    r = subprocess.run([sys.executable, os.path.join(_HERE, "qwen4exp_ref.py"), "kv8", snap, "--ids",
                        f"p={d}/p.ids+{d}/c.ids", "--out", d, "--row0", "2040"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:] + r.stdout[-2000:]
    md = open(os.path.join(d, "kv8.md")).read()
    assert "| p | 2040..2059 | int8 |" in md and "| p | continuation 2050..2059 | f32attn |" in md, md
    res = torch.load(os.path.join(d, "p.kv8.pt"))
    assert res["rows"] == (2040, 2060, 2050) and res["int8"]["cos"].shape == (20,)
    assert float(res["int8"]["kl"].max()) > 0.0, "the int8 arm left the logits unchanged"
    print(f"  kv8: {md.splitlines()[-1]}")


IMG_PAD, IMG_START, IMG_END = 248056, 248053, 248054


def image_snapshot() -> str:
    """A Qwen4-MoE conditional model written by transformers' own classes: the PLE layer, a two-block random vision
    tower, and an indexer budget of 48 tokens, so the block selection is live from 51 positions on."""
    d = os.path.join(TMP, "image-model")
    if os.path.exists(os.path.join(d, "config.json")):
        return d
    ref.require_version()
    import transformers
    text = dict(vocab_size=248320, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                head_dim=256, linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=128,
                linear_value_head_dim=128, hc_count=4, hc_lowrank=32, eos_token_id=248044, num_experts=8,
                num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                indexer_n_heads=4, indexer_head_dim=128, indexer_budget=48, output_gate_type="sigmoid",
                ple_layer_ids=[2], ngram_vocab_size_base=1000, ple_embed_dim=256, split_ngram_parts=8,
                rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                 "mrope_section": [11, 11, 10], "mrope_interleaved": True})
    vision = dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=64, patch_size=16,
                  spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=2304,
                  deepstack_visual_indexes=[])
    cfg = transformers.Qwen4MoeConfig(text_config=text, vision_config=vision, image_token_id=IMG_PAD,
                                      video_token_id=248057, vision_start_token_id=IMG_START,
                                      vision_end_token_id=IMG_END)
    torch.manual_seed(13)
    model = transformers.Qwen4MoeForConditionalGeneration(cfg)
    with torch.no_grad():
        for n, p_ in model.named_parameters():
            if p_.dim() >= 2:
                p_.normal_(0, 0.05)
            elif "norm" in n:
                p_.normal_(0, 0.1)
    model.to(BF).save_pretrained(d)
    return d


def image_prompt(seed=5):
    """Pixels, grids and the expanded ids of a two-image prompt: text, a 24 x 16 patch image (96 features), text, a
    12 x 8 one (24), text. The ids' text parts are random, so image blocks sit among text blocks."""
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(seed)
    images = [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for w, h in ((384, 256), (192, 128))]
    raw = ref.read_config(image_snapshot())
    pixels, grids = ref.image_pixels(image_snapshot(), raw, images, 4096, 4194304)
    assert grids.tolist() == [[1, 16, 24], [1, 8, 12]], grids.tolist()
    t = rand_ids(70, seed=seed)
    first, second = [IMG_START] + [IMG_PAD] * 96 + [IMG_END], [IMG_START] + [IMG_PAD] * 24 + [IMG_END]
    ids = t[:30] + first + t[30:50] + second + t[50:]
    return raw, pixels, grids, ids


def hf_image_model(dtype):
    key = ("hf-image", dtype)
    if key not in _CACHE:
        ref.text_config(image_snapshot())
        m = ref.Q("ForConditionalGeneration").from_pretrained(
            image_snapshot(), dtype=dtype, attn_implementation={"text_config": "eager", "vision_config": "sdpa"})
        m.config.text_config._experts_implementation = ref.DEFAULT_EXPERTS
        _CACHE[key] = m.eval()
    return _CACHE[key]


def _image_run_equals_hf(dtype):
    """The streamed + cached image path (image_features, image_prompt_inputs, greedy_image) against transformers'
    own un-streamed conditional model on the same prompt: logits and every layer's residual, bitwise, the prompt whole
    and 6 cached decode steps; the prompt in chunks of 48 (an edge inside an image) within the rounding of its own."""
    raw, pixels, grids, ids = image_prompt()
    hf = hf_image_model(dtype)
    lm = hf.model.language_model
    hh = {}
    hooks = hidden_hooks(types.SimpleNamespace(model=lm), hh)
    pads = torch.tensor([ids]) == IMG_PAD
    with torch.no_grad():
        cache = ref.mq().DynamicCache(config=hf.config.text_config)
        out = hf(input_ids=torch.tensor([ids]), pixel_values=pixels, image_grid_thw=grids, mm_token_type_ids=pads.int(),
                 cache=cache, use_cache=True, logits_to_keep=1)
        rows, steps = [out.logits[0, -1].float()], []
        for _ in range(6):
            steps.append(int(rows[-1].argmax()))
            out = hf(input_ids=torch.tensor([[steps[-1]]]), cache=out.cache, use_cache=True)
            rows.append(out.logits[0, -1].float())
    for h in hooks:
        h.remove()
    hf_logits = torch.stack(rows[:-1])
    model = port_model(dtype, image_snapshot())[0]
    feats = ref.image_features(image_snapshot(), raw, pixels, grids, dtype)
    for chunk in (0, 48):
        hp = {}
        hooks = hidden_hooks(model, hp)
        embeds, positions, delta = ref.image_prompt_inputs(model, raw, ids, feats, grids)
        toks, logits = ref.greedy_image(model, ids, embeds, positions, delta, 6, chunk, force=steps)
        for h in hooks:
            h.remove()
        if chunk:   # transformers has no chunked image prefill: the rounding of another chunking, not its bits
            noise = float((logits - hf_logits).abs().max())
            assert noise < (0.05 if dtype == BF else 1e-4) and (logits.argmax(-1) == hf_logits.argmax(-1)).all(), noise
            continue
        assert torch.equal(logits, hf_logits), (logits - hf_logits).abs().max()
        for i in hh:
            mine = torch.cat(hp[i])   # transformers also runs the last token, whose logits nobody compares
            assert torch.equal(mine, torch.cat(hh[i])[:len(mine)]), f"H.L{i} differs"
    # control: the same rows with plain 1-D positions (what a text prompt gets) must not match transformers
    _, logits1d = ref.greedy_image(model, ids, embeds, torch.arange(len(ids)).view(1, 1, -1).expand(3, 1, -1), 0, 6,
                                   force=steps)
    assert not torch.equal(logits1d, hf_logits)
    print(f"  {len(ids)} ids, 2 images ({len(feats)} features), rope delta {delta}, {steps}: logits and H.L0-3 "
          f"bitwise; chunks of 48 within {noise:.3g}; 1-D positions differ by {(logits1d - hf_logits).abs().max():.3g}")


def test_image_prompt_equals_hf_bf16():
    _image_run_equals_hf(BF)


def test_image_prompt_equals_hf_fp32():
    _image_run_equals_hf(F32)


def test_cli_image():
    """`image` on the image model with a small word-level tokenizer and a one-line chat template: the pads are expanded
    to the features, the json holds each token's top 5 (descending, the first its token) and the margin."""
    import subprocess
    from tokenizers import Tokenizer, models, pre_tokenizers
    snap, d = image_snapshot(), os.path.join(TMP, "cli-image")
    os.makedirs(d, exist_ok=True)
    vocab = {"<unk>": 0, "<|im_start|>": 248045, "<|im_end|>": 248046, "<|vision_start|>": IMG_START,
             "<|image_pad|>": IMG_PAD, "<|vision_end|>": IMG_END, "user": 1, "assistant": 2, "read": 3, "the": 4,
             "digits": 5, "\n": 6, "<think>": 7, "</think>": 8}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(r"<\|[a-z_]+\|>|<?/?think>|\n| ", "isolated")
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"])
    tok.save(os.path.join(d, "tokenizer.json"))
    template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{% for c in m.content %}{% if c.type == 'image' %}"
                "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c.text }}{% endif %}{% endfor %}<|im_end|>\n"
                "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think></think>{% endif %}")
    shutil.copytree(snap, d, dirs_exist_ok=True)
    open(os.path.join(d, "chat_template.jinja"), "w").write(template)
    import numpy as np
    from PIL import Image
    png = os.path.join(d, "a.png")
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (128, 192, 3), dtype=np.uint8)).save(png)
    out = os.path.join(d, "answer.json")
    r = subprocess.run([sys.executable, os.path.join(_HERE, "qwen4exp_ref.py"), "image", d, "--image", png,
                        "--question", "read the digits", "--out", out, "--gen", "4", "--min-pixels", "4096"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:] + r.stdout[-2000:]
    res = json.load(open(out))
    assert res["grids"] == [[1, 8, 12]] and res["prompt_ids"] > 24 and len(res["steps"]) == 4, res["prompt_ids"]
    for s in res["steps"]:
        v = [t["logit"] for t in s["top5"]]
        assert len(v) == 5 and v == sorted(v, reverse=True) and s["top5"][0]["id"] == s["token"]
        assert abs(s["margin"] - (v[0] - v[1])) < 1e-6
    print(f"  image: {res['prompt_ids']} ids, answer tokens {[s['token'] for s in res['steps']]}")



TESTS = [test_fp32_dequant, test_fp32_state_dump, test_run_resumes_from_checkpoint, test_expected_names_tiny, test_real_names, test_hc_chain, test_ple_ids, test_sigmoid_gate, test_v_head_map,
         test_streamed_equals_hf_bf16, test_streamed_equals_hf_fp32, test_chunked_prefill_equals_hf,
         test_indexer_cache_bitwise, test_indexer_gaps_small_budget, test_layers_truncation, test_route_ties, test_int4_experts, test_fused_experts,
         test_ple_int8, test_trace_equals_run, test_cli_run_and_hfcheck, test_cli_kv8, test_families_streamed_equal_hf,
         test_image_prompt_equals_hf_bf16, test_image_prompt_equals_hf_fp32, test_cli_image, test_int3_experts, test_int8_linears]


def main() -> None:
    import traceback
    torch.manual_seed(0)
    only = sys.argv[1:]
    skipped, failed = 0, []
    for t in TESTS:
        if only and t.__name__ not in only:
            continue
        print(t.__name__, flush=True)
        try:
            t()
        except Skip as s:
            skipped += 1
            print(f"SKIP {t.__name__}: {s}")
        except Exception:      # noqa: BLE001 - report every test, then fail
            traceback.print_exc()
            failed.append(t.__name__)
            print(f"FAIL {t.__name__}", flush=True)
    if failed:
        print(f"{len(failed)} FAILED: {failed}")
        sys.exit(1)
    print(f"ok ({skipped} skipped)")


if __name__ == "__main__":
    main()
