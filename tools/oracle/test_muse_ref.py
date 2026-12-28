# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""muse_ref.py on the tiny checkpoint (muse_make_tiny.py), bitwise against the two implementations it restates:

  * recipe hf  == transformers' MuseGlimmerForConditionalGeneration (eager) on the dequantised weights, bf16 and fp32,
    the prompt pass and a cached decode past the sliding window;
  * recipe qat == Meta's ExecuTorch MuseGlimmerModel with its torchao 8da4w packed weights, built as its converter
    builds Muse Glimmer 1.5 (fp32 norm gains, fp32 SwiGLU, 4-bit K/V on the global layers, q/k rows interleaved),
    SDPA replaced by muse_ref.attention_f32 (the one op the reference declares), prompt and decode.

MUSE_ET names ET's examples/models/muse-glimmer directory (pytorch/executorch); without it, or without torchao, the
ET tests skip. Run from the repository root: python -m pytest -q tools/oracle/test_muse_ref.py"""

import importlib.util
import json
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from tools.oracle import dequant as DQ
from tools.oracle import muse_ref as M
from tools.oracle.muse_make_tiny import make_tiny

PROMPT = [1, 5, 9, 33, 70, 101, 7, 7, 300, 12, 44, 3]      # 12 ids: past the window of 8
FORCE = [17, 200, 5, 409, 63, 2]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("muse")
    dense = make_tiny(path)
    return path, dense


def same(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape, a.dtype, b.dtype)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def ref_of(path, recipe, mode):
    src = M.Checkpoint(str(path))
    return M.MuseRef(src.cfg, src, recipe=recipe, mode=mode, prefetch=False)


# --------------------------------------------------------------------------------------------
# the stored formats

def test_dequant_rule(tiny):
    """packed_quant_config.json's unpack and dequant, written out a second way."""
    path, dense = tiny
    sd = load_file(str(path / "model.safetensors"))
    base = M.TEXT + "layers.0.mlp.down_proj"
    p, s, o = sd[base + ".weight_packed"], sd[base + ".weight_scale"], sd[base + ".weight_offset"]
    q = torch.empty(p.shape[0], p.shape[1] * 2, dtype=torch.uint8)
    q[:, 0::2], q[:, 1::2] = p & 15, p >> 4
    w = ((q.float().view(q.shape[0], -1, 256) + o.float()[..., None]) * s.float()[..., None]).view_as(q.float())
    same(M.dequant_fq4(p, s, o, 256), w.bfloat16(), "dequant")
    same(DQ.dequant_fractional_q4(p, s, o, 256), w.bfloat16(), "dequant.py fractional_q4")
    same(dense[base + ".weight"], w.bfloat16(), "make_tiny's dense twin")


def test_bf16_form_reads_the_same(tiny, tmp_path):
    """The BF16 release's form (`.weight` tensors) runs the same forward as the packed form."""
    path, _ = tiny
    make_tiny(tmp_path, bf16=True)
    a = ref_of(path, "qat", "bf16").forward(PROMPT, 0, [None] * 8)
    b = ref_of(tmp_path, "qat", "bf16").forward(PROMPT, 0, [None] * 8)
    same(a, b, "logits")


def test_act_quant_codes():
    """Per-token INT8: codes in [-127, 127], the row's amax maps to +-127, the scale an fp16 value."""
    x = torch.randn(5, 300).bfloat16()
    x[2] = 0
    c, s = M.quant_act_int8(x)
    assert c.abs().max() <= 127 and torch.equal(c, c.round())
    assert torch.equal(s, s.half().float())
    assert torch.equal(c[[0, 1, 3, 4]].abs().amax(-1), torch.full((4,), 127.0))
    assert s[2].item() == 2 ** -24 and not c[2].any()


def test_k_groups_interleaved():
    """K's 4-bit groups run in the interleaved head_dim order: an outlier in HF dim 0 shares its group with HF dims
    0..15 and 64..79, so the other dims of those keep the coarse step and the rest stay fine."""
    d, gs = 128, 32
    k = (torch.arange(d, dtype=torch.float32) % 7 / 100).reshape(1, 1, 1, d)
    k[..., 0] = 10.0
    out = M.qdq_k_interleaved(k, gs)
    p = M.interleave_perm(d)
    assert torch.equal(out[..., p], M.qdq_fq4(k[..., p], gs))
    err = (out - k).abs()[0, 0, 0]
    coarse = torch.cat([torch.arange(1, 16), torch.arange(64, 80)])
    fine = torch.tensor([i for i in range(d) if i not in set(coarse.tolist()) | {0}])
    assert err[coarse].max() > 0.05 and err[fine].max() < 0.01


# --------------------------------------------------------------------------------------------
# recipe hf == transformers

def hf_model(path, dense, dtype):
    from transformers.models.muse_glimmer import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
    config = json.loads((path / "config.json").read_text())
    config.pop("quantization_config")
    cfg = MuseGlimmerConfig(**config)
    torch.manual_seed(0)
    # as from_pretrained builds it: the default dtype set, the rotary inv_freq kept fp32
    model = MuseGlimmerForConditionalGeneration._from_config(cfg, dtype=dtype, attn_implementation="eager").eval()
    assert model.model.language_model.rotary_emb.inv_freq.dtype == torch.float32
    missing, unexpected = model.load_state_dict({k: v.to(dtype) for k, v in dense.items()}, strict=False)
    assert not unexpected and all(".vision_" in k for k in missing), (missing[:5], unexpected[:5])
    return model


@pytest.mark.parametrize("mode", ["bf16", "f32"])
def test_hf_parity(tiny, mode):
    path, dense = tiny
    dtype = torch.bfloat16 if mode == "bf16" else torch.float32
    model = hf_model(path, dense, dtype)
    ref = ref_of(path, "hf", mode)
    with torch.no_grad():
        out = model(input_ids=torch.tensor([PROMPT]), use_cache=True, output_hidden_states=True)
    cache = ref.new_cache()
    rec = M.Recorder(len(PROMPT))
    same(ref.forward(PROMPT, 0, cache, rec), out.logits[0].float(), "prompt logits")
    for i in range(7):     # hidden_states[i + 1] is layer i's output (the last one is taken after the final norm)
        same(rec.t[f"resid.L{i}"][0], out.hidden_states[i + 1][0], f"resid.L{i}")
    past = out.past_key_values
    for step, tok in enumerate(FORCE):
        with torch.no_grad():
            o = model(input_ids=torch.tensor([[tok]]), past_key_values=past, use_cache=True)
        past = o.past_key_values
        same(ref.forward([tok], len(PROMPT) + step, cache), o.logits[0].float(), f"decode step {step}")


def test_hf_window_boundaries(tiny):
    """Exact parity below (6), at (8), and past (12) the sliding window of 8, prompt + cached decode."""
    path, dense = tiny
    model = hf_model(path, dense, torch.bfloat16)
    ref = ref_of(path, "hf", "bf16")
    for plen in (6, 8, 12):
        ids = PROMPT[:plen]
        cache = ref.new_cache()
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), use_cache=True)
        same(ref.forward(ids, 0, cache), out.logits[0].float(), f"len={plen} prompt")
        past = out.past_key_values
        for step, tok in enumerate(FORCE[:3]):
            with torch.no_grad():
                o = model(input_ids=torch.tensor([[tok]]), past_key_values=past, use_cache=True)
            past = o.past_key_values
            same(ref.forward([tok], plen + step, cache), o.logits[0].float(), f"len={plen} step={step}")


def test_hf_high_position(tiny):
    """Exact parity at high start positions near 1M (RoPE fp32 angle arithmetic)."""
    path, dense = tiny
    model = hf_model(path, dense, torch.float32)
    ref = ref_of(path, "hf", "f32")
    pos0 = 1_000_000
    ids = PROMPT[:6]
    pos = torch.arange(pos0, pos0 + len(ids)).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), position_ids=pos, use_cache=False)
    same(ref.forward(ids, pos0, ref.new_cache()), out.logits[0].float(), f"high pos0={pos0}")


def test_cached_decode_is_the_full_forward(tiny):
    """qat: a cached decode reads what the full forward reads (the sliding layers' kept 7 keys suffice)."""
    path, _ = tiny
    ref = ref_of(path, "qat", "f32")
    full = ref.forward(PROMPT + FORCE, 0, ref.new_cache())
    logits, _ = ref.generate(PROMPT, len(FORCE), force=FORCE)
    torch.testing.assert_close(logits, full, rtol=1e-5, atol=1e-5)
    assert torch.equal(logits.argmax(-1), full.argmax(-1))


# --------------------------------------------------------------------------------------------
# recipe qat == Meta's ExecuTorch model

def et_modules():
    root = os.environ.get("MUSE_ET")
    if not root or not os.path.isfile(os.path.join(root, "model", "model.py")):
        pytest.skip("MUSE_ET does not name ExecuTorch's examples/models/muse-glimmer")
    try:
        import torchao  # noqa: F401
    except ImportError:
        pytest.skip("torchao is not installed (ET's 8da4w reference needs it)")
    out = []
    for name in ("model", "torchao_8da4w_reference"):
        spec = importlib.util.spec_from_file_location(f"muse_et_{name}", os.path.join(root, "model", f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        out.append(mod)
    return out


def et_model(path, et, packed):
    """ET's model as its converter (loaders/convert_hf_checkpoint.py native_params with a 1.5 QAT spec) builds it,
    projections unfused, the release's packed weights wrapped in Int4WeightInt8ActTensor."""
    text = json.loads((path / "config.json").read_text())["text_config"]
    W, d, D = text["sliding_window"], text["head_dim"], text["hidden_size"]
    cfg = et.MuseGlimmerConfig(
        dim=D, n_layers=text["num_hidden_layers"], n_heads=text["num_attention_heads"],
        n_kv_heads=text["num_key_value_heads"], head_dim=d, vocab_size=text["vocab_size"],
        ffn_dim_multiplier=text["intermediate_size"] / D, max_seq_len=32, norm_eps=text["rms_norm_eps"],
        post_norm_eps=text["post_norm_eps"], rope_theta=text["rope_parameters"]["rope_theta"],
        output_multiplier=text["output_multiplier"], output_soft_cap_temp=text["final_logit_softcapping"],
        global_attn_cfg=f"[{W},{W},{W},0]", fuse_qkv=False, fuse_gate_up=False,
        fp32_norm_gains=True, swiglu_fp32=True, kv_fq4_group_size=32)
    model = et.MuseGlimmerModel(cfg).eval()
    for i in range(cfg.n_layers):
        assert model.layers[i].self_attn.use_rope == (text["layer_types"][i] == "sliding_attention")
    sd = load_file(str(path / "model.safetensors"))
    perm = M.interleave_perm(d)

    def wrap(base, rotary=False):
        t = [sd[base + n] for n in (".weight_packed", ".weight_scale", ".weight_offset")]
        if rotary:   # convert_hf_checkpoint.interleave_rotary_rows on every field
            t = [x.unflatten(0, (-1, d))[:, perm].flatten(0, 1).contiguous() for x in t]
        return packed.Int4WeightInt8ActTensor(*t, 256)

    def gain(name, centre):
        return (sd[name] + centre).float()

    want = {"embed_tokens.weight": wrap(M.TEXT + "embed_tokens"), "lm_head.weight": wrap("lm_head"),
            "output_norm.weight": gain(M.TEXT + "norm.weight", 0.0)}
    for i in range(cfg.n_layers):
        p, q = f"{M.TEXT}layers.{i}.", f"layers.{i}."
        for hf, et_name in (("self_attn.q_proj", "self_attn.q_proj"), ("self_attn.k_proj", "self_attn.k_proj"),
                            ("self_attn.v_proj", "self_attn.v_proj"), ("self_attn.gate_proj", "self_attn.og_proj"),
                            ("self_attn.o_proj", "self_attn.o_proj"), ("mlp.gate_proj", "mlp.gate_proj"),
                            ("mlp.up_proj", "mlp.up_proj"), ("mlp.down_proj", "mlp.down_proj")):
            want[q + et_name + ".weight"] = wrap(p + hf, hf in ("self_attn.q_proj", "self_attn.k_proj"))
        for hf, et_name in (("input_layernorm", "self_attn.qkv_proj_norm"), ("post_attention_layernorm", "post_attn_norm"),
                            ("pre_feedforward_layernorm", "mlp.norm"), ("post_feedforward_layernorm", "post_ffn_norm")):
            want[q + et_name + ".weight"] = gain(p + hf + ".weight", 1.0)
    model.load_state_dict(want, strict=True, assign=True)
    for layer in model.layers:       # the runtime's bf16 K/V cache (materialize_runtime_buffers)
        kv = layer.self_attn.kv_cache
        kv.k_cache, kv.v_cache = kv.k_cache.bfloat16(), kv.v_cache.bfloat16()
    return model


def test_et_parity(tiny, monkeypatch):
    path, _ = tiny
    et, packed = et_modules()
    model = et_model(path, et, packed)
    # a ring of W + 18 - 1 slots holds all 18 positions in order, so its keys are summed in the reference's order
    model.set_max_prefill_chunk(len(PROMPT) + len(FORCE))

    def sdpa(q, k, v, attn_mask=None, is_causal=False, enable_gqa=False, scale=None):
        assert attn_mask.dtype == torch.bool and not is_causal and enable_gqa
        return M.attention_f32(q, k, v, attn_mask, q.shape[1] // k.shape[1], scale)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", sdpa)
    ref = ref_of(path, "qat", "bf16")
    cache = ref.new_cache()
    with torch.no_grad():
        theirs = model(torch.tensor([PROMPT]), torch.arange(len(PROMPT)))[0]
    same(ref.forward(PROMPT, 0, cache), theirs, "prompt logits")
    for step, tok in enumerate(FORCE):
        pos = len(PROMPT) + step
        with torch.no_grad():
            theirs = model(torch.tensor([[tok]]), torch.tensor([pos]))[0]
        same(ref.forward([tok], pos, cache), theirs, f"decode step {step}")


def test_et_dequant(tiny):
    """ET's Int4WeightInt8ActTensor rows == dequant_fq4, and its packed linear == Ops.linear (qat, bf16)."""
    path, _ = tiny
    _, packed = et_modules()
    sd = load_file(str(path / "model.safetensors"))
    base = M.TEXT + "layers.1.mlp.gate_proj"
    t = [sd[base + n] for n in (".weight_packed", ".weight_scale", ".weight_offset")]
    w = packed.Int4WeightInt8ActTensor(*t, 256)
    same(w._rows(slice(None)), M.dequant_fq4(*t, 256), "rows")
    x = torch.randn(3, 256).bfloat16()
    same(torch.nn.functional.linear(x, w), M.Ops("qat").linear(x, M.dequant_fq4(*t, 256)), "linear")


def test_split_scale_is_a_scale_per_column_range():
    """split_scale 2: each half of an o_proj / down_proj input row is quantised by its own largest value."""
    torch.manual_seed(3)
    x = torch.randn(5, 64) * torch.tensor([1.0] * 32 + [0.01] * 32)
    w = torch.randn(8, 64).to(torch.bfloat16)
    whole, halves = M.Ops("qat", "f32"), M.Ops("qat", "f32", split_scale=2)
    same(halves.linear(x, w), whole.linear(x, w), "an input no card splits")
    want = torch.cat([c * s for c, s in (M.quant_act_int8(x[:, :32], False), M.quant_act_int8(x[:, 32:], False))], -1)
    same(halves.linear(x, w, split=True), F.linear(want, w.float()), "two scales a row")
    assert not torch.equal(halves.linear(x, w, split=True), whole.linear(x, w, split=True))


# --------------------------------------------------------------------------------------------
# the `run` command's file

def test_run_writes_the_golden_layout(tiny, tmp_path, monkeypatch):
    """`run` on two prompts at once: each file holds what generate() computes for its prompt alone. The bf16 twin,
    forced with the judge's tokens in passes of 5 rows, keeps only the taps asked for, its rows in the judge's
    context."""
    path, _ = tiny
    prompts = {"a": PROMPT, "b": PROMPT[3:] + [8, 2, 250]}
    args = ["muse_ref.py", "run", str(path), "--gen", "4", "--mode", "f32"]
    for k, ids in prompts.items():
        (tmp_path / f"{k}.ids").write_text(" ".join(map(str, ids)))
        args += ["--prompt", str(tmp_path / f"{k}.ids"), "--out", str(tmp_path / f"{k}.safetensors")]
    twin = ["muse_ref.py", "run", str(path), "--gen", "4", "--mode", "bf16", "--taps", "resid", "--chunk", "5",
            "--prompt", str(tmp_path / "a.ids"), "--out", str(tmp_path / "a16.safetensors"),
            "--force", str(tmp_path / "a.safetensors")]
    try:
        monkeypatch.setattr(sys, "argv", args)
        M.main()
        monkeypatch.setattr(sys, "argv", twin)
        M.main()
        for k, ids in prompts.items():
            got = load_file(str(tmp_path / f"{k}.safetensors"))
            ref = ref_of(path, "qat", "f32")
            rec = M.Recorder(len(ids))
            logits, toks = ref.generate(ids, 4, rec)
            assert got["tokens"].tolist() == toks
            same(got["logits"], logits, f"{k}: logits")
            same(got["nll"], M.nll(logits[: len(ids)], ids), f"{k}: nll")
            assert len(got) == 3 + 1 + 3 * ref.c.num_hidden_layers
            for name in ("embed", "mixer.L3", "mlp.L4", "resid.L7"):
                same(got[name], torch.cat(rec.t[name])[: len(ids)], f"{k}: {name}")
        got = load_file(str(tmp_path / "a16.safetensors"))
        judge = load_file(str(tmp_path / "a.safetensors"))
        ref = ref_of(path, "qat", "bf16")
        rec = M.Recorder(len(PROMPT))
        logits, _ = ref.generate(PROMPT, 4, rec, force=judge["tokens"].tolist())
        assert sorted(got) == sorted(["logits", "tokens", "nll"] + [f"resid.L{i}" for i in range(ref.c.num_hidden_layers)])
        assert torch.equal(got["tokens"], judge["tokens"])
        same(got["logits"], logits, "the forced twin's logits")
        same(got["resid.L7"], torch.cat(rec.t["resid.L7"])[: len(PROMPT)], "the forced twin's last residual")
    finally:
        M.cpu_bf16.uninstall()
