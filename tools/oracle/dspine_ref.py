#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Tencent's DSpine block drafter (DSpineDraftModel, tencent/Qwen3.8-27B-DSpine-b16) in torch: the draft forward and
the serial last-write refinement, rounding point by rounding point as the reference's MLX port (github.com/Tencent/DSpine,
dspine_mlx/dspine_mlx: model.py, bridge.py, propose.py), which mirrors its SGLang eager forward.

    d = Drafter(drafter_dir, target_dir, device="xpu")   # target_dir: the target's embedding and lm_head rows
    d.serial_tables(cache="tables.safetensors")          # TG [V, R], TSV [V, 2R] (bf16), built once
    plane = d.context(taps)                              # taps [N, 5 x H] (target_layer_ids order), positions 0..N-1
    out = d.draft(plane, anchors=[p...], anchor_ids=[ids[p]...], rows=16)

A block of T rows at the anchor's position p: row 0 the anchor id, rows 1..T-1 the mask id; row r at position p + r
proposes the id at p + r + 1. It sees the context positions < p within the window (a key at k is seen by a query at q
when q - k < window) and the block's rows 0..r (causal). The context plane is hidden_norm(fc(taps)) of the target's
taps after its layers target_layer_ids (the residual a layer returns) at the committed positions.

Rounding (the reference's bf16 activations): every linear rounds its output to bf16 (fp32 sums); RMSNorm rounds the
normalised row to bf16 and then its product with the weight; RoPE (the half-split form) rotates in fp32 and rounds;
attention in fp32 over the bf16 q / k / v, its output rounded; silu(g) * u as nn.silu's x * sigmoid(x) in bf16; each
residual add rounds. The bridge after layer i (DSpineCodeBridge.__call__) on raw = the layer's bf16 output:
    rms = sqrt(max(mean(raw^2), FLT_MIN)) fp32, normalized = bf16(raw / (rms + eps))
    projected = bf16(normalized @ R_i^T) (R_i = early_read_weights[i], read_weight for the last layer)
    codes = bf16(32 projected / (||projected|| + eps)), row 0's = bf16(32 codebook[anchor])
    packed = bf16(codes @ [gate; predecessor_gate; prev]^T) = q | s | v
    message[t] = bf16(sigmoid(q[t] + s[t - 1] + gate.bias) v[t - 1]) for t >= 1, row 0 zero
    out = bf16(raw + rms bf16(message @ feature_write_weights[i]^T)) on rows >= 1, row 0 = raw
    next = the next layer's input_layernorm (the final norm after the last) of out, in the bridge's explicit two
           roundings; the last write's raw / rms / packed are kept (the stash).
Head: the target's lm_head over rows 1..T-1 (bf16 logits), the top head_topk ids a row in ascending id order (a tie at
the cut goes to the lower id). Refinement (RefinementTail.greedy): base[j][c] = (raw_j * norm_w) . head[cand_j[c]],
the sender of row j the anchor (j = 0) or cand_{j-1}[k], m = sigmoid(q_j + TSV[sender][:R] + gate.bias) *
TSV[sender][R:], score[j][k][c] = base[j][c] + rms_j (m . TG[cand_j[c]]), the chain row 0 from column 0, row j from
row j - 1's pick. `table` is RefinementTail.sampled_table: the exact refined logits [n][sender][cand] (the refined
row raw + rms (gate * value) @ W^T normalised and times norm_w, against the candidates' head rows) - the conditional
distribution a sampled chain or a draft tree reads.

On the CPU every bf16 product is computed in fp32 and rounded (an AVX2 CPU has no bf16 matmul); on a GPU the bf16
matmul itself.

    dspine_ref.py rows --drafter D --target T --taps F.taps.safetensors --anchor P [--rows 16] --out rows.safetensors
        one block at anchor P of a tap dump (its ids, its taps of positions < P): the final rows, the stash, the
        candidates, the greedy chain and the table - what tools/oracle/dspine_mlx_rows.py compares against the reference
"""
from __future__ import annotations

import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import torch  # noqa: E402
from safetensors import safe_open
from safetensors.torch import load_file, save_file

F32_TINY = torch.finfo(torch.float32).tiny
BF = torch.bfloat16


def snapshot_tensors(path: str) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            out.update({k.removeprefix("model."): v for k, v in load_file(os.path.join(path, f)).items()})
    return out


def target_rows(target_dir: str, suffix: str) -> torch.Tensor:
    """The target's one tensor whose name ends with `suffix` (lm_head.weight, embed_tokens.weight), bf16 as stored."""
    with open(os.path.join(target_dir, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    names = [n for n in wm if n.endswith(suffix) and not n.startswith(("mtp.", "model.visual", "visual"))]
    if len(names) != 1:
        raise ValueError(f"{target_dir}: {suffix} ambiguous: {names}")
    with safe_open(os.path.join(target_dir, wm[names[0]]), framework="pt", device="cpu") as f:
        return f.get_tensor(names[0])


class Config:
    def __init__(self, drafter_dir: str):
        with open(os.path.join(drafter_dir, "config.json")) as f:
            c = json.load(f)
        dc = c["dflash_config"]
        if c["architectures"][0] != "DSpineDraftModel" or not dc.get("draft_block_causal"):
            raise ValueError(f"{drafter_dir}: not a causal DSpineDraftModel")
        if dc.get("selected_prefix_decode_mode") != "serial" or dc.get("selected_prefix_terminal"):
            raise ValueError("only the serial decode without a terminal write")
        if dc["selected_prefix_feature_layers"] != list(range(1, c["num_hidden_layers"] + 1)):
            raise ValueError("a bridge write after every layer is required")
        b = dc["selected_prefix_code_bridge"]
        self.hidden, self.layers, self.ffn = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"]
        self.heads, self.kv_heads, self.head_dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.eps, self.theta, self.window = c["rms_norm_eps"], float(c["rope_theta"]), c.get("sliding_window")
        self.vocab, self.block_size, self.mask_id = c["vocab_size"], c["block_size"], dc["mask_token_id"]
        self.taps = list(dc["target_layer_ids"])
        self.code, self.rank, self.bridge_eps = b["code_size"], b["rank"], float(b["eps"])
        self.topk = c["code_bridge_second_pass"]["head_topk"]


class Drafter:
    def __init__(self, drafter_dir: str, target_dir: str, device: str = "cpu", lm_head: torch.Tensor | None = None,
                 embed: torch.Tensor | None = None, tensors: dict[str, torch.Tensor] | None = None):
        """`tensors` replaces the checkpoint's backbone tensors (fc, layers: an int4 export dequantised); the
        bridge and the norms always come from `drafter_dir`."""
        self.c = c = Config(drafter_dir)
        self.dev = torch.device(device)
        self.gpu = self.dev.type != "cpu"
        w = snapshot_tensors(drafter_dir)
        for n in ("draft_block_causal_version", "last_write_refine_version", "selected_prefix_bridge.independent_write_version",
                  "selected_prefix_bridge.terminal_disabled_version"):
            if int(w.pop(n)) != 1:
                raise ValueError(f"unsupported {n}")
        if torch.any(w.pop("selected_prefix_bridge.out.weight") != 0):
            raise ValueError("a nonzero terminal projection (the reference refuses it)")
        if tensors is not None:
            w.update({k: v for k, v in tensors.items() if k.startswith(("fc.", "layers."))})
        self.w = {k: v.to(BF).to(self.dev) for k, v in w.items()}
        bp = "selected_prefix_bridge."
        self.packed = torch.cat([self.w[bp + "gate.weight"], self.w[bp + "predecessor_gate.weight"],
                                 self.w[bp + "prev.weight"]], 0)
        self.gate_b = self.w[bp + "gate.bias"].float()
        self.codebook = self.w.pop(bp + "codebook")
        self.head = (lm_head if lm_head is not None else target_rows(target_dir, "lm_head.weight")).to(BF).to(self.dev)
        self.embed = (embed if embed is not None else target_rows(target_dir, "embed_tokens.weight")).to(BF).to(self.dev)
        inv = 1.0 / (c.theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float64) / c.head_dim))
        self.inv_freq = inv
        self.tg = self.tsv = None

    # -- rounding helpers --------------------------------------------------------------------------------------------

    def lin(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """bf16(x @ w^T), fp32 sums."""
        if self.gpu:
            return torch.matmul(x.to(BF), w.t())
        return torch.matmul(x.float(), w.float().t()).to(BF)

    @staticmethod
    def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        f = x.float()
        y = (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).to(BF)
        return (y.float() * w.float()).to(BF)

    def rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x [..., P, heads, hd] at positions pos [..., P]; the half-split rotation in fp32, rounded."""
        ang = pos.cpu().to(torch.float64)[..., None] * self.inv_freq
        cos, sin = ang.cos().float().to(self.dev)[..., None, :], ang.sin().float().to(self.dev)[..., None, :]
        h = x.shape[-1] // 2
        a, b = x[..., :h].float(), x[..., h:].float()
        return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(BF)

    # -- context -----------------------------------------------------------------------------------------------------

    def context(self, taps: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """taps [N, 5 x H] of positions 0..N-1 -> per layer (k [N, kv, hd] after k_norm and RoPE, v [N, kv, hd])."""
        c = self.c
        ctx = self.rms(self.lin(taps.to(self.dev), self.w["fc.weight"]), self.w["hidden_norm.weight"], c.eps)
        pos = torch.arange(taps.shape[0])
        out = []
        for i in range(c.layers):
            L = f"layers.{i}.self_attn."
            k = self.lin(ctx, self.w[L + "k_proj.weight"]).view(-1, c.kv_heads, c.head_dim)
            k = self.rope(self.rms(k, self.w[L + "k_norm.weight"], c.eps), pos)
            v = self.lin(ctx, self.w[L + "v_proj.weight"]).view(-1, c.kv_heads, c.head_dim)
            out.append((k, v))
        return out

    # -- the block forward -------------------------------------------------------------------------------------------

    def _attention(self, i: int, x, qpos, kv, anchors):
        c, L = self.c, f"layers.{i}.self_attn."
        B, T, _ = x.shape
        q = self.rope(self.rms(self.lin(x, self.w[L + "q_proj.weight"]).view(B, T, c.heads, c.head_dim),
                               self.w[L + "q_norm.weight"], c.eps), qpos)
        kb = self.rope(self.rms(self.lin(x, self.w[L + "k_proj.weight"]).view(B, T, c.kv_heads, c.head_dim),
                                self.w[L + "k_norm.weight"], c.eps), qpos)
        vb = self.lin(x, self.w[L + "v_proj.weight"]).view(B, T, c.kv_heads, c.head_dim)
        kc, vc = kv
        N, g = kc.shape[0], c.heads // c.kv_heads
        qf = q.float().view(B, T, c.kv_heads, g, c.head_dim)
        s_c = torch.einsum("btkgd,nkd->bkgtn", qf, kc.float())
        s_b = torch.einsum("btkgd,bskd->bkgts", qf, kb.float())
        kpos = torch.arange(N, device=self.dev)
        qp = qpos.to(self.dev)
        vis_c = kpos[None, None, :] < anchors.to(self.dev)[:, None, None]
        if c.window is not None:
            vis_c = vis_c & (qp[:, :, None] - kpos[None, None, :] < c.window)
        vis_b = torch.ones(T, T, dtype=torch.bool, device=self.dev).tril()[None].expand(B, T, T)
        s = torch.cat([s_c.masked_fill(~vis_c[:, None, None], float("-inf")),
                       s_b.masked_fill(~vis_b[:, None, None], float("-inf"))], -1) * c.head_dim ** -0.5
        p = torch.softmax(s, -1)
        o = torch.einsum("bkgtn,nkd->btkgd", p[..., :N], vc.float()) + \
            torch.einsum("bkgts,bskd->btkgd", p[..., N:], vb.float())
        return self.lin(o.reshape(B, T, c.heads * c.head_dim).to(BF), self.w[L + "o_proj.weight"])

    def _mlp(self, i: int, x):
        L = f"layers.{i}.mlp."
        g = self.lin(x, self.w[L + "gate_proj.weight"])
        u = self.lin(x, self.w[L + "up_proj.weight"])
        a = (g.float() * torch.sigmoid(g.float()).to(BF).float()).to(BF)
        return self.lin((a.float() * u.float()).to(BF), self.w[L + "down_proj.weight"])

    def _bridge(self, i: int, out, anchor_ids, next_w):
        """DSpineCodeBridge.__call__ after layer i: (the next layer's normalised input, the written row, the stash)."""
        c, bp = self.c, "selected_prefix_bridge."
        B, T, H = out.shape
        f = out.float()
        rms = torch.sqrt(torch.clamp(f.pow(2).mean(-1), min=F32_TINY))
        normalized = (f / (rms[..., None] + c.bridge_eps)).to(BF)
        read = self.w[bp + "read_weight"] if i == c.layers - 1 else self.w[bp + "early_read_weights"][i]
        projected = self.lin(normalized, read).float()
        codes = (math.sqrt(c.code) * projected / (projected.norm(dim=-1, keepdim=True) + c.bridge_eps)).to(BF)
        anchor_codes = (math.sqrt(c.code) * self.codebook[anchor_ids.to(self.dev)].float()).to(BF)
        codes = torch.cat([anchor_codes[:, None], codes[:, 1:]], 1)
        packed = self.lin(codes, self.packed)
        q, s, v = packed.float().split(c.rank, -1)
        gate = torch.sigmoid(q[:, 1:] + s[:, :-1] + self.gate_b)
        message = torch.cat([torch.zeros_like(q[:, :1]), gate * v[:, :-1]], 1).to(BF)
        delta = self.lin(message, self.w[bp + "feature_write_weights"][i]).float()
        delta[:, 0] = 0
        new = (f + rms[..., None] * delta).to(BF)
        x = new.float()
        y = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + c.eps)).to(BF)
        normed = (y.float() * next_w.float()).to(BF)
        return normed, new, (out, rms, packed)

    def forward(self, kv, anchors, anchor_ids, rows: int):
        """B blocks of `rows` rows at the anchors' positions: (final normalised rows [B, T, H], stash (raw, rms, packed))."""
        c = self.c
        anchors = torch.as_tensor(anchors, dtype=torch.long)
        anchor_ids = torch.as_tensor(anchor_ids, dtype=torch.long)
        B, T = anchors.shape[0], rows
        ids = torch.full((B, T), c.mask_id, dtype=torch.long)
        ids[:, 0] = anchor_ids
        qpos = anchors[:, None] + torch.arange(T)[None]
        resid = self.embed[ids.to(self.dev)]
        x = self.rms(resid, self.w["layers.0.input_layernorm.weight"], c.eps)
        stash = None
        for i in range(c.layers):
            L = f"layers.{i}."
            h = (resid.float() + self._attention(i, x, qpos, kv[i], anchors).float()).to(BF)
            m = self._mlp(i, self.rms(h, self.w[L + "post_attention_layernorm.weight"], c.eps))
            out = (h.float() + m.float()).to(BF)
            nw = self.w[f"layers.{i + 1}.input_layernorm.weight"] if i + 1 < c.layers else self.w["norm.weight"]
            x, resid, stash = self._bridge(i, out, anchor_ids, nw)
        return x, stash

    # -- head and refinement -----------------------------------------------------------------------------------------

    def serial_tables(self, cache: str | None = None, chunk: int = 8192):
        """build_serial_tables: TG = bf16(bf16(head * norm_w) @ feature_write_weights[-1]), TSV = bf16(bf16(32 codebook)
        @ [predecessor_gate; prev]^T), saved to / read from `cache`."""
        c = self.c
        if cache and os.path.exists(cache):
            t = load_file(cache)
            self.tg, self.tsv = t["tg"].to(self.dev), t["tsv"].to(self.dev)
            return
        nw = self.w["norm.weight"].float()
        wb = self.w["selected_prefix_bridge.feature_write_weights"][-1]          # [H, R]
        pv = self.packed[c.rank:]                                                 # [2R, C]
        tg, tsv = [], []
        for a in range(0, c.vocab, chunk):
            b = min(a + chunk, c.vocab)
            tg.append(self.lin((self.head[a:b].float() * nw).to(BF), wb.t()))
            tsv.append(self.lin((math.sqrt(c.code) * self.codebook[a:b].float()).to(BF), pv))
        self.tg, self.tsv = torch.cat(tg), torch.cat(tsv)
        if cache:
            save_file({"tg": self.tg.cpu().contiguous(), "tsv": self.tsv.cpu().contiguous()}, cache)

    def candidates(self, rows: torch.Tensor) -> torch.Tensor:
        """The top head_topk ids of each row's bf16 logits, ascending ids; a tie at the cut goes to the lower id."""
        k = self.c.topk
        logits = self.lin(rows, self.head).float()                              # [M, V]
        kth = torch.topk(logits, k, -1).values[:, -1:]
        gt = logits > kth
        eq = logits == kth
        need = k - gt.sum(-1, keepdim=True)
        take = gt | (eq & (eq.cumsum(-1) <= need))
        return take.nonzero()[:, 1].view(-1, k)

    def refine(self, rows, stash, anchor_ids):
        """rows [B, n, H] (final rows 1..T-1), the stash of B blocks -> (chain ids [B, n], cand [B, n, K],
        table [B, n, K(sender), K(cand)] the exact refined logits)."""
        c, K, R = self.c, self.c.topk, self.c.rank
        raw, rms, packed = stash
        B, n, H = rows.shape
        raw, rms, q = raw[:, 1:].float(), rms[:, 1:].float(), packed[:, 1:, :R].float()
        cand = self.candidates(rows.reshape(B * n, H)).view(B, n, K)
        nw = self.w["norm.weight"].float()
        head_rows = self.head[cand].float()                                       # [B, n, K, H]
        base = torch.einsum("bnh,bnkh->bnk", raw * nw, head_rows)
        sid = torch.cat([anchor_ids.to(self.dev)[:, None, None].expand(B, 1, K), cand[:, :-1]], 1)
        tsv = self.tsv[sid].float()
        m = torch.sigmoid(q[:, :, None] + tsv[..., :R] + self.gate_b) * tsv[..., R:]      # [B, n, K, R]
        s = torch.einsum("bnkr,bncr->bnkc", m, self.tg[cand].float())
        score = base[:, :, None, :] + rms[:, :, None, None] * s
        idx = score.argmax(-1)                                                    # [B, n, K]
        j = idx[:, 0, 0]
        chain = []
        ar = torch.arange(B, device=self.dev)
        for i in range(n):
            chain.append(cand[ar, i, j])
            if i + 1 < n:
                j = idx[ar, i + 1, j]
        chain = torch.stack(chain, 1)
        # sampled_table: the refined row per (row, sender), normalised, against the candidates' head rows
        e = math.sqrt(c.code) * self.codebook[sid].float()                         # [B, n, K, C]
        bp = "selected_prefix_bridge."
        gate = torch.sigmoid(q[:, :, None] + e @ self.w[bp + "predecessor_gate.weight"].float().t() + self.gate_b)
        value = e @ self.w[bp + "prev.weight"].float().t()
        refined = raw[:, :, None] + rms[:, :, None, None] * ((gate * value) @
                                                             self.w[bp + "feature_write_weights"][-1].float().t())
        normalized = refined / torch.sqrt(refined.pow(2).mean(-1, keepdim=True) + c.eps) * nw
        table = torch.einsum("bnkh,bnch->bnkc", normalized, head_rows)
        return chain, cand, table

    def draft(self, kv, anchors, anchor_ids, rows: int = 16):
        anchor_ids = torch.as_tensor(anchor_ids, dtype=torch.long)
        x, stash = self.forward(kv, anchors, anchor_ids, rows)
        chain, cand, table = self.refine(x[:, 1:], stash, anchor_ids)
        return {"rows": x, "raw": stash[0], "rms": stash[1], "packed": stash[2], "chain": chain, "cand": cand,
                "table": table}


def read_taps(path: str, layers: list[int]) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """A tap dump (dump_taps.py's format, tap_from 0): ids [n], taps [n, len(layers) x H] in `layers` order, metadata."""
    with safe_open(path, framework="pt", device="cpu") as f:
        md = dict(f.metadata())
        if int(md["tap_from"]) != 0:
            raise ValueError(f"{path}: taps from {md['tap_from']}, the replay needs every position")
        have = [int(i) for i in md["layers"].split(",")]
        if sorted(have) != sorted(layers):
            raise ValueError(f"{path}: taps of layers {have}, the drafter reads {layers}")
        return f.get_tensor("ids").long(), torch.cat([f.get_tensor(f"tap.L{i}") for i in layers], -1), md


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--drafter", required=True)
    r.add_argument("--target", required=True)
    r.add_argument("--taps", required=True)
    r.add_argument("--anchor", type=int, required=True)
    r.add_argument("--rows", type=int, default=16)
    r.add_argument("--tables", default=None, help="TG / TSV cache file")
    r.add_argument("--device", default="cpu")
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    d = Drafter(a.drafter, a.target, a.device)
    ids, taps, _ = read_taps(a.taps, d.c.taps)
    d.serial_tables(a.tables)
    o = d.draft(d.context(taps[: a.anchor]), [a.anchor], [int(ids[a.anchor])], a.rows)
    save_file({k: v[0].cpu().contiguous() for k, v in o.items()} |
              {"ids": ids.contiguous(), "anchor": torch.tensor([a.anchor])}, a.out)
    print(f"rows of one block at {a.anchor}: chain {o['chain'][0].tolist()}")
