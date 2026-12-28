#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Ids a round of a block drafter on recorded texts, as chains and as draft trees: Qwen3.8-27B's DFlash 2 drafter
(z-lab's or our int4 export) and Tencent's DSpine (dspine_ref.py), replayed on the target's own texts and taps.

    drafter_replay.py draft --kind dflash2|dspine --drafter D --target T --dumps DIR --out OUT.safetensors
                            [--tensors EXPORT] [--device xpu] [--batch 64] [--tables F]
    drafter_replay.py walk OUT.safetensors [...] [--md table.md] [--policy chain7:36.0,tree7:36.5,tree15:42.0]
    drafter_replay.py fit OUT.safetensors [...]
    drafter_replay.py walk OUT.safetensors [...] --rows 1:28.1,2:27.9,...,8:29.8,16:35.5 --draft 7:4.6,15:4.9

**The texts.** A dump (probe_dflash_iter --engine-taps --generate T, one a prompt of a list) holds the prompt and the
quantised target's own continuation - greedy, or sampled at T - and the target's taps at every position (tap_from 0).
In a greedy text the target's argmax after every position is the next id, so a draft is accepted exactly when it
equals the text; in a sampled text the next id is the target's draw, and a draft fixed before the draw (a point mass)
is accepted with the target's p of it - the same event as "equals the draw" - so the walk below is a sampled run of
greedy drafts (the drafts themselves are the greedy chain or tree, not draws from the drafter).

**draft.** For every anchor p of the continuation (n_prompt <= p <= n - 2) one block at p over the taps of positions
< p: the chain (the drafter's greedy walk), the candidates (its top 16 a row) and the table [row][sender][candidate]
of the row's scores given the previous row's pick (DFlash 2: the selector's edge scores, unary + pred . hid . succ;
DSpine: the exact refined logits, dspine_ref.py's `table`). DFlash 2 drafts a block of 8 (7 rows), in fp32 over its
weights (an int4 export dequantised exactly), the target's bf16 head in fp32; DSpine a block of 16 (15 rows) in its
reference rounding (bf16), the head's bf16 logits.

**walk.** From the first id of the continuation each round takes the anchor at p, keeps the drafts the text agrees
with and moves p by the kept count + 1 (the target's own id), the last round cut at the text's end; ids a round =
the continuation's ids / rounds. Arms:
  chain K      the first K ids of the chain (DSpine's rows are causal, so K 7's are the 16-row block's first 7)
  tree N       N nodes best-first by the drafter's log-probabilities (each row's softmax over its 16 candidates,
               conditioned on the parent's pick through the table), at most the block's rows deep; the kept count is
               the depth of the deepest node on the text's path. N nodes verify in N + 1 rows.
Per category (the dump name's part before '/') and overall.

A text recorded with its request's `seed` (muse_dflash_test --record) was drawn with position-keyed noise
(server::draw: the largest log p + g, g from the key, the position and the id), and its chain is the drafter's walk under
the same noise. There a row's scores are S / T + g before the softmax, as the walk reads them; --noise off leaves g out.
--sharp B multiplies them (one value, or greedy:B,sampled:B by the file name's part); `fit` finds B. --starts N walks each
text from its first N positions and takes them together.

**fit.** Over every position whose drafts so far are the text's: the B under which softmax(B x scores) gives the text's
next id the highest likelihood among the 16 candidates, how often it is among them, and by bins of the stated
probability how often a candidate was the text's id (B 1 and the fitted B).

**policy** (--policy LIST:MS,...: each list's round ms, a fixed table - draft + verify + the rest, as the engine's
budget tables give it). Every round takes the list with the most expected ids a ms: 1 (the target's own id) + a
chain's cumulative top-1 probabilities over its K rows, or + a tree's nodes' path probabilities (the drafter's own
log-softmax, the same best-first tree as the tree arm). Prints t/s (ids per round ms) per category for each listed
arm fixed and for the policy, the policy's share of the per-category best arm's gain over the first listed arm, how
often each list was taken, and the taken trees' shapes (depth, leaves, nodes with more than one child: each one a GDN
state the tree verify saves and restores).

**K policies** (--rows M:MS,... the verify list of M rows' ms, --draft K:MS,... the draft pass's ms at up to K drafts):
a chain of K drafts verifies on the narrowest listed list of at least K + 1 rows, K 0 is the plain step (no draft).
Prints t/s per category for: the fixed chains (K 7 and the block's deepest); `adaptive`, the served policy
(server::AdaptiveK, tools/spec/lookup_accept.py's line-for-line copy, one per text: its K from the text's
acceptance so far over this table, K 0..the block's deepest); `stop`, a per-round choice after the draft (the K
with the most 1 + cumulative drafter probabilities per ms, the draft priced at the deepest K: the block drafts whole).
"""
from __future__ import annotations

import glob
import heapq
import importlib.util
import json
import math
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

ARMS = (("chain", 7), ("chain", 15), ("tree", 7), ("tree", 15))


def _load(name: str, path: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def dump_meta(path: str) -> dict:
    with safe_open(path, framework="pt", device="cpu") as f:
        md = dict(f.metadata())
    return {"name": md["name"], "n_prompt": int(md["n_prompt"]), "n": int(md["n"]), "tap_from": int(md["tap_from"])}


# ------------------------------------------------------------------------------------------------------- DFlash 2


class DFlash2:
    """quantize/dflash/model.py's batched DFlash 2 forward in fp32, then dflash_ref's head, top 16, edges and walk."""

    def __init__(self, drafter_dir: str, target_dir: str, device: str, head: torch.Tensor, embed: torch.Tensor):
        M = _load("dflash_model", os.path.join(_HERE, "..", "quantize", "dflash", "model.py"))
        self.ref, self.dev = M.ref, torch.device(device)
        self.m = M.load(drafter_dir, dtype=torch.float32).to(self.dev)
        self.c = c = self.m.dflash
        if c.version != 2 or c.final_logit_softcapping > 0:
            raise ValueError("DFlash 2 without a softcap")
        self.head, self.embed = head.to(self.dev).float(), embed                  # fp32 like the forward
        self.mask = self.ref.read_mask_embedding(drafter_dir, c.mask_token_id)
        self.rows = c.block_size - 1

    def draft(self, ids: torch.Tensor, taps: torch.Tensor, anchors: list[int]):
        c, dev, T = self.c, self.dev, self.c.block_size
        N, A = int(anchors[-1]), len(anchors)
        kpos = torch.arange(N)
        block = torch.tensor([[int(ids[p])] + [c.mask_token_id] * (T - 1) for p in anchors]).view(-1)
        emb = self.embed[block].float()
        if self.mask is not None:
            emb[block == c.mask_token_id] = self.mask.float()
        emb = emb * c.input_embedding_scale
        qpos = torch.tensor([p + j for p in anchors for j in range(T)])
        x = {"taps": taps[:N].float()[None].to(dev), "embeds": emb[None].to(dev), "qpos": qpos[None].to(dev),
             "kpos": kpos[None].to(dev), "q_rope": rope_table(qpos, c.head_dim, c.rope_theta)[None].to(dev),
             "k_rope": rope_table(kpos, c.head_dim, c.rope_theta)[None].to(dev)}
        ctx = self.m.encoder(x["taps"])
        h = x["embeds"]
        for layer in self.m.layers:
            h = layer(h, ctx=ctx, qpos=x["qpos"], kpos=x["kpos"], q_rope=x["q_rope"], k_rope=x["k_rope"])
        h = self.m.norm(h).view(A, T, -1)[:, 1:]                                 # [A, 7, H]
        logits = h.reshape(-1, h.shape[-1]) @ self.head.t()
        k = c.selector_top_k
        val, cand = topk_desc(logits, k)
        unary = (val * c.output_multiplier).view(A, self.rows, k)
        cand = cand.view(A, self.rows, k)
        hid = self.m.candidate_selector(h)                                        # [A, 7, r]
        pred = self.m.candidate_selector.predecessor_codebook
        succ = self.m.candidate_selector.successor_codebook
        anchor_ids = torch.tensor([int(ids[p]) for p in anchors], device=dev)
        prev = torch.cat([anchor_ids[:, None, None].expand(A, 1, k), cand[:, :-1]], 1)
        P = pred[prev].float() * hid[:, :, None, :]
        S = unary[:, :, None, :] + torch.einsum("bjar,bjcr->bjac", P, succ[cand].float())
        return chain_walk(S, cand), cand, S


# ------------------------------------------------------------------------------------------------------- DSpine


class DSpine:
    def __init__(self, drafter_dir: str, target_dir: str, device: str, head, embed, tensors: str | None, tables: str):
        R = _load("dspine_ref", os.path.join(_HERE, "dspine_ref.py"))
        backbone = None
        if tensors:   # an int4 export of the backbone, dequantised (dflash_ref reads AutoRound's GPTQ packing)
            ref = _load("dflash_ref", os.path.join(_HERE, "dflash_ref.py"))
            with open(os.path.join(tensors, "config.json")) as f:
                backbone = ref.read_drafter_tensors(tensors, types.SimpleNamespace(raw=json.load(f)))
        self.d = R.Drafter(drafter_dir, target_dir, device, lm_head=head, embed=embed, tensors=backbone)
        self.d.serial_tables(tables)
        self.rows = self.d.c.block_size - 1
        self.read_taps = R.read_taps

    def draft(self, ids: torch.Tensor, taps: torch.Tensor, anchors: list[int]):
        kv = self.d.context(taps[: int(anchors[-1])])
        o = self.d.draft(kv, anchors, [int(ids[p]) for p in anchors], self.rows + 1)
        return o["chain"], o["cand"], o["table"]


def rope_table(pos: torch.Tensor, head_dim: int, theta: float) -> torch.Tensor:
    """model.py's RoPE input: [N, head_dim] cos | sin in float64, kept float32 as int32 bits (calib.py's rope_table)."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    ang = pos.to(torch.float64)[:, None] * inv[None]
    return torch.cat([ang.cos(), ang.sin()], -1).float().view(torch.int32)


def topk_desc(logits: torch.Tensor, k: int):
    """The top k of each row, descending, equal values in increasing id order (dflash_ref.top_k_stable)."""
    kth = torch.topk(logits, k, -1).values[:, -1:]
    gt, eq = logits > kth, logits == kth
    take = gt | (eq & (eq.cumsum(-1) <= k - gt.sum(-1, keepdim=True)))
    ids = take.nonzero()[:, 1].view(-1, k)
    val = logits.gather(1, ids)
    order = torch.sort(val, dim=-1, descending=True, stable=True).indices          # ids ascending -> stable keeps lower id
    return val.gather(1, order), ids.gather(1, order)


def chain_walk(S: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """The greedy walk over [B, n, sender, cand]: row 0 from sender 0, row j from row j - 1's pick."""
    B, n = S.shape[:2]
    ar = torch.arange(B, device=S.device)
    j = S[:, 0, 0].argmax(-1)
    out = []
    for i in range(n):
        out.append(cand[ar, i, j])
        if i + 1 < n:
            j = S[ar, i + 1, j].argmax(-1)
    return torch.stack(out, 1)


# ------------------------------------------------------------------------------------------------------- draft


def run_draft(a) -> None:
    torch.set_grad_enabled(False)
    dumps = sorted(glob.glob(os.path.join(a.dumps, "*.taps.safetensors")))
    if not dumps:
        raise SystemExit(f"no *.taps.safetensors in {a.dumps}")
    R = _load("dspine_ref", os.path.join(_HERE, "dspine_ref.py"))
    head = R.target_rows(a.target, "lm_head.weight")
    embed = R.target_rows(a.target, "embed_tokens.weight")
    if a.kind == "dflash2":
        d = DFlash2(a.drafter, a.target, a.device, head, embed)
        layers = d.c.target_layer_ids
    else:
        d = DSpine(a.drafter, a.target, a.device, head, embed, a.tensors, a.tables)
        layers = d.d.c.taps
    out = {}
    meta = {"kind": a.kind, "drafter": a.drafter, "tensors": a.tensors or "", "rows": str(d.rows)}
    for path in dumps:
        md = dump_meta(path)
        if md["tap_from"] != 0:
            raise SystemExit(f"{path}: taps from {md['tap_from']}")
        with safe_open(path, framework="pt", device="cpu") as f:
            have = [int(i) for i in f.metadata()["layers"].split(",")]
            if have != list(layers):
                raise SystemExit(f"{path}: taps of layers {have}, the drafter reads {list(layers)}")
            ids = f.get_tensor("ids").long()
            taps = torch.cat([f.get_tensor(f"tap.L{i}") for i in layers], -1)
        ps = list(range(md["n_prompt"], md["n"] - 1))
        chains, cands, tables = [], [], []
        for b in range(0, len(ps), a.batch):
            ch, ca, ta = d.draft(ids, taps, ps[b:b + a.batch])
            chains.append(ch.int().cpu())
            cands.append(ca.int().cpu())
            tables.append(ta.float().cpu())
        key = md["name"].replace("/", "__")
        out[key + ".ids"] = ids.int()
        out[key + ".chain"] = torch.cat(chains)
        out[key + ".cand"] = torch.cat(cands)
        out[key + ".table"] = torch.cat(tables)
        meta[key] = json.dumps({"name": md["name"], "n_prompt": md["n_prompt"], "n": md["n"]})
        print(f"{md['name']}: {len(ps)} anchors", flush=True)
    save_file(out, a.out, metadata=meta)


# ------------------------------------------------------------------------------------------------------- walk


def best_first(cand, logp, nodes: int, depth: int) -> dict:
    """`nodes` nodes (at most `depth` deep) best-first by cumulative log-probability: {path key: its log-probability}.
    cand [n][K] ids, logp [n][sender][cand]; ties to the lower (score, row, candidate index)."""
    heap = [(-logp[0][0][c], 0, c, (c,)) for c in range(len(cand[0]))]
    heapq.heapify(heap)
    picked = {}
    while heap and len(picked) < nodes:
        s, j, c, key = heapq.heappop(heap)
        picked[key] = -s
        if j + 1 < depth:
            for c2 in range(len(cand[j + 1])):
                heapq.heappush(heap, (s - logp[j + 1][c][c2], j + 1, c2, key + (c2,)))
    return picked


def tree_kept(cand, logp, text: list[int], nodes: int, depth: int, picked: dict | None = None) -> int:
    """The kept count of a best-first tree (best_first's, or `picked`): the depth of the deepest selected node on the
    text's path. text the ids after p."""
    path = []
    for j in range(min(depth, len(text))):
        hit = [c for c in range(len(cand[j])) if cand[j][c] == text[j]]
        if not hit:
            break
        path.append(hit[0])
    if not path:
        return 0
    if picked is None:
        picked = best_first(cand, logp, nodes, depth)
    kept = 0
    while kept < len(path) and tuple(path[:kept + 1]) in picked:
        kept += 1
    return kept


def noise_uniform(key: int, pos: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """server::noise_uniform at the positions `pos` (broadcast against `ids`), float64."""
    M = 0xFFFFFFFF

    def rotl(x, r):
        return ((x << r) | (x >> (32 - r))) & M

    def mix(h, k):
        k = (k * 0xCC9E2D51) & M
        k = (rotl(k, 15) * 0x1B873593) & M
        return (rotl(h ^ k, 13) * 5 + 0xE6546B64) & M

    h = torch.zeros_like(ids + pos)
    for k in (torch.tensor(key & M), torch.tensor((key >> 32) & M), (pos + (1 << 30)) & M, ids):
        h = mix(h, k)
    h = h ^ 16
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & M
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & M
    h = h ^ (h >> 16)
    return (h >> 16).double() * 2.0**-16 + ((h & 0xFFFF).double() + 0.5) * 2.0**-32


def row_scores(t: dict, key: str, md: dict, noise: bool = True) -> torch.Tensor:
    """The table a round's rows are read by, [positions][rows][sender][candidate]: S, or S / T + g for a text drawn with
    its request's noise."""
    S = t[key + ".table"].double()
    T = float(md.get("temperature", 0.0))
    if T <= 0 or "seed" not in md:
        return S
    S = S / T
    if not noise:
        return S
    cand = t[key + ".cand"].long()
    pos = md["n_prompt"] + torch.arange(cand.shape[0])[:, None, None] + torch.arange(cand.shape[1])[None, :, None]
    u = noise_uniform(int(md["seed"]), pos, cand)
    return S - torch.log(-torch.log1p(-u))[:, :, None, :]


def read_recording(path: str) -> tuple[dict, dict]:
    """The tensors and the metadata of a recording. Read here: the engine's writer starts each tensor at a multiple of 8
    bytes, gaps the safetensors library refuses."""
    with open(path, "rb") as f:
        head = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        data = bytearray(f.read())
    meta = head.pop("__metadata__", {})
    kinds = {"I32": torch.int32, "F32": torch.float32}
    t = {k: torch.frombuffer(data, dtype=kinds[v["dtype"]], count=math.prod(v["shape"]), offset=v["data_offsets"][0])
         .view(v["shape"]) for k, v in head.items()}
    return t, meta


def recorded(path: str):
    """(tensors, key, about) of each recorded text."""
    t, meta = read_recording(path)
    for key, js in meta.items():
        if key[:1].isalpha() and key not in ("kind", "drafter", "tensors", "rows"):
            yield t, key, json.loads(js)


def block_rows(path: str) -> int:
    return int(read_recording(path)[1]["rows"])


def texts(path: str, a):
    """(category, ids, chain, cand, log-probabilities, n_prompt, n) of each recorded text."""
    sharp = 1.0
    for item in (a.sharp or "1").split(","):
        name, _, v = item.rpartition(":")
        if name in os.path.basename(path):
            sharp = float(v)
    for t, key, md in recorded(path):
        logp = torch.log_softmax(sharp * row_scores(t, key, md, a.noise == "on"), -1).tolist()
        yield (md["name"].split("/")[0], t[key + ".ids"].tolist(), t[key + ".chain"].tolist(), t[key + ".cand"].tolist(),
               logp, md["n_prompt"], md["n"])


def run_fit(a) -> None:
    for path in a.files:
        rows, hits, miss, by_row, pick = [], [], 0, {}, 0
        for t, key, md in recorded(path):
            x = row_scores(t, key, md, a.noise == "on")
            ids, cand, chain = t[key + ".ids"].tolist(), t[key + ".cand"].tolist(), t[key + ".chain"].tolist()
            for p in range(x.shape[0]):
                sender, own = 0, True
                for j in range(x.shape[1]):
                    at = md["n_prompt"] + p + 1 + j
                    if at >= md["n"]:
                        break
                    if own:   # the walk's own scores name its pick
                        c = int(x[p, j, sender].argmax())
                        pick += cand[p][j][c] != chain[p][j]
                    n = by_row.setdefault(j, [0, 0])
                    n[0] += 1
                    if ids[at] not in cand[p][j]:
                        miss += 1
                        rows.append(x[p, j, sender])
                        hits.append(-1)
                        break
                    n[1] += 1
                    c = cand[p][j].index(ids[at])
                    rows.append(x[p, j, sender])
                    hits.append(c)
                    own = own and ids[at] == chain[p][j]
                    sender = c
        X, y = torch.stack(rows), torch.tensor(hits)
        inside = y >= 0

        def nll(b):
            return float(-torch.log_softmax(b * X[inside], -1).gather(1, y[inside][:, None]).mean())

        best = min((0.3 + 0.05 * i for i in range(75)), key=nll)
        print(f"\n{os.path.basename(path)}: {len(hits)} rows on the text's path, {100 * miss / len(hits):.1f} % of "
              f"them have an id off the candidates; {pick} rows whose largest score is not the walk's pick")
        print(f"sharp {best:.2f}: {nll(best):.4f} nats a row (1.00: {nll(1.0):.4f})")
        print("among the candidates by row: " + ", ".join(f"{j} {v[1] / v[0]:.3f}" for j, v in sorted(by_row.items())))
        edges = [0, .01, .02, .05, .1, .2, .35, .5, .7, .85, .95, .99, 1.0001]
        for b in (1.0, best):
            P = torch.softmax(b * X, -1)
            hit = torch.zeros_like(P).scatter_(1, y.clamp(min=0)[:, None], inside.double()[:, None])
            line = []
            for lo, hi in zip(edges, edges[1:]):
                m = (P >= lo) & (P < hi)
                if m.sum():
                    line.append(f"{float(P[m].mean()):.3f} -> {float(hit[m].mean()):.3f} ({int(m.sum())})")
            print(f"sharp {b:.2f}, stated -> measured (rows): " + "; ".join(line))


def walk_one(chain, cand, logp, ids, n_prompt: int, n: int, arm: tuple[str, int], rows: int, start: int = 0):
    kind, size = arm
    p, rounds = n_prompt + start, 0
    while p < n - 1:
        a = p - n_prompt
        text = ids[p + 1:n]
        if kind == "chain":
            kept = chain_kept(chain[a], text, size, rows)
        else:
            kept = tree_kept(cand[a], logp[a], text, size, rows)
        p += min(kept + 1, n - 1 - p)
        rounds += 1
    return n - 1 - n_prompt - start, rounds


def chain_kept(chain_a, text: list[int], size: int, rows: int) -> int:
    kept = 0
    while kept < min(size, rows, len(text)) and chain_a[kept] == text[kept]:
        kept += 1
    return kept


def chain_expected(chain_a, cand_a, logp_a, size: int) -> float:
    """1 + the chain's cumulative probabilities over its first `size` rows (its picks' places among the candidates)."""
    e, cum, sender = 1.0, 0.0, 0
    for j in range(size):
        if chain_a[j] not in cand_a[j]:
            break
        c = cand_a[j].index(chain_a[j])
        cum += logp_a[j][sender][c]
        e += math.exp(cum)
        sender = c
    return e


def tree_shape(picked: dict) -> tuple[int, int, int]:
    """(depth, leaves, branching nodes - more than one child, the anchor counted) of a tree's path keys."""
    children = {}
    for key in picked:
        children[key[:-1]] = children.get(key[:-1], 0) + 1
    leaves = sum(1 for key in picked if key not in children)
    return max(len(k) for k in picked), leaves, sum(1 for n in children.values() if n > 1)


def policy_one(chain, cand, logp, ids, n_prompt: int, n: int, arms: list, rows: int, taken: dict, shapes: list,
               start: int = 0):
    """The policy over `arms` ((kind, size, ms), ...): ids, the rounds' ms; `taken` counts each arm, `shapes` gets each
    taken tree's tree_shape."""
    p, ms = n_prompt + start, 0.0
    while p < n - 1:
        a = p - n_prompt
        text = ids[p + 1:n]
        best, pick, trees = -1.0, None, {}
        for kind, size, cost in arms:
            if kind == "chain":
                e = chain_expected(chain[a], cand[a], logp[a], min(size, rows))
            else:
                trees[size] = best_first(cand[a], logp[a], size, rows)
                e = 1.0 + sum(math.exp(v) for v in trees[size].values())
            if e / cost > best:
                best, pick = e / cost, (kind, size, cost)
        kind, size, cost = pick
        if kind == "chain":
            kept = chain_kept(chain[a], text, size, rows)
        else:
            kept = tree_kept(cand[a], logp[a], text, size, rows, trees[size])
            shapes.append(tree_shape(trees[size]))
        taken[(kind, size)] = taken.get((kind, size), 0) + 1
        p += min(kept + 1, n - 1 - p)
        ms += cost
    return n - 1 - n_prompt - start, ms


def parse_policy(text: str) -> list:
    arms = []
    for item in text.split(","):
        name, ms = item.split(":")
        kind = "chain" if name.startswith("chain") else "tree"
        arms.append((kind, int(name[len(kind):]), float(ms)))
    return arms


def run_policy(a) -> None:
    arms = parse_policy(a.policy)
    lines = []
    for path in a.files:
        rows = block_rows(path)
        label = a.label.get(path, os.path.basename(path).removesuffix(".safetensors"))
        acc, taken, shapes = {}, {}, []
        for cat, ids, chain, cand, logp, n_prompt, n in texts(path, a):
            for arm in arms + [("policy", 0, 0.0)]:
                for start in range(min(a.starts, n - 1 - n_prompt)):
                    if arm[0] == "policy":
                        ids_n, ms = policy_one(chain, cand, logp, ids, n_prompt, n, arms, rows, taken, shapes, start)
                    else:
                        ids_n, rounds = walk_one(chain, cand, logp, ids, n_prompt, n, arm[:2], rows, start)
                        ms = rounds * arm[2]
                    for c in (cat, "overall"):
                        s = acc.setdefault((c, arm[:2]), [0, 0.0])
                        s[0] += ids_n
                        s[1] += ms
        cats = sorted({c for c, _ in acc if c != "overall"}) + ["overall"]
        tps = {k: 1000.0 * v[0] / v[1] for k, v in acc.items()}
        lines += [f"\n{label} (t/s by the round table {a.policy})", "| arm | " + " | ".join(cats) + " |",
                  "|---|" + "---:|" * len(cats)]
        for arm in arms + [("policy", 0, 0.0)]:
            name = "policy" if arm[0] == "policy" else f"{arm[0]} {arm[1]} ({arm[2]:g} ms)"
            lines.append(f"| {name} | " + " | ".join(f"{tps[(c, arm[:2])]:.1f}" for c in cats) + " |")
        base = arms[0][:2]
        share = []
        for c in cats:
            best = max(tps[(c, arm[:2])] for arm in arms)
            gain = best - tps[(c, base)]
            share.append(f"{100 * (tps[(c, ('policy', 0))] - tps[(c, base)]) / gain:.0f} %" if gain > 0 else "-")
        lines.append("| policy's share of the best arm's gain | " + " | ".join(share) + " |")
        total = sum(taken.values())
        lines.append("taken: " + ", ".join(f"{k} {s} {100 * v / total:.1f} %" for (k, s), v in sorted(taken.items())))
        if shapes:
            for i, what in enumerate(("depth", "leaves", "branching nodes")):
                v = sorted(x[i] for x in shapes)
                lines.append(f"taken trees' {what}: mean {sum(v) / len(v):.2f}, p90 {v[int(0.9 * (len(v) - 1))]}, "
                             f"max {v[-1]}")
    text = "\n".join(lines)
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text + "\n")


def parse_ms(text: str) -> dict:
    return {int(k): float(v) for k, v in (item.split(":") for item in text.split(","))}


def k_ms(rows_ms: dict, draft_ms: dict, k: int, drafted: int | None = None) -> float:
    """A round of k drafts: the narrowest listed list of at least k + 1 rows, and the draft pass at `drafted` (k when
    None) drafts - the narrowest listed draft of at least that many; k 0 the plain step."""
    verify = rows_ms[min(m for m in rows_ms if m >= k + 1)]
    d = k if drafted is None else drafted
    return verify if d == 0 else verify + draft_ms[min(x for x in draft_ms if x >= d)]


def chain_cum(chain_a, cand_a, logp_a, size: int) -> list[float]:
    """The chain's cumulative probabilities over its first `size` rows (chain_expected's terms)."""
    out, cum, sender = [], 0.0, 0
    for j in range(size):
        if chain_a[j] not in cand_a[j]:
            break
        c = cand_a[j].index(chain_a[j])
        cum += logp_a[j][sender][c]
        out.append(math.exp(cum))
        sender = c
    return out + [0.0] * (size - len(out))


def run_costs(a) -> None:
    rows_ms, draft_ms = parse_ms(a.rows), parse_ms(a.draft)
    LA = _load("lookup_accept", os.path.join(_HERE, "..", "spec", "lookup_accept.py"))
    plain = rows_ms[1]
    lines = []
    for path in a.files:
        t = load_file(path)
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = dict(f.metadata())
        rows = int(meta["rows"])
        label = a.label.get(path, os.path.basename(path).removesuffix(".safetensors"))
        ks = range(rows + 1)
        verify = [k_ms(rows_ms, draft_ms, k, 0) / plain for k in ks]
        draft = [(k_ms(rows_ms, draft_ms, k) - k_ms(rows_ms, draft_ms, k, 0)) / plain for k in ks[1:]]
        arms = [f"chain {k}" for k in sorted({min(7, rows), rows})] + ["adaptive", "stop"]
        acc, taken = {}, {"adaptive": [0] * (rows + 1), "stop": [0] * (rows + 1)}
        for key, js in meta.items():
            if not key[:1].isalpha() or key in ("kind", "drafter", "tensors", "rows"):
                continue
            md = json.loads(js)
            cat = md["name"].split("/")[0]
            ids = t[key + ".ids"].tolist()
            chain = t[key + ".chain"].tolist()
            cand = t[key + ".cand"].tolist()
            logp = torch.log_softmax(t[key + ".table"].float(), -1).tolist()
            n_prompt, n = md["n_prompt"], md["n"]
            for arm in arms:
                pol = LA.AdaptiveK(verify, draft, rows) if arm == "adaptive" else None
                p, ms = n_prompt, 0.0
                while p < n - 1:
                    i = p - n_prompt
                    if arm.startswith("chain"):
                        k = int(arm.split()[1])
                    elif pol is not None:
                        k = pol.next()
                    else:
                        cum = chain_cum(chain[i], cand[i], logp[i], rows)
                        k = max(ks, key=lambda x: (1.0 + sum(cum[:x])) / k_ms(rows_ms, draft_ms, x, rows))
                    kept = chain_kept(chain[i], ids[p + 1:n], k, rows)
                    if pol is not None:
                        pol.observe(k, kept)
                    if arm in taken:
                        taken[arm][k] += 1
                    ms += k_ms(rows_ms, draft_ms, k, rows if arm == "stop" else None)
                    p += min(kept + 1, n - 1 - p)
                for c in (cat, "overall"):
                    s = acc.setdefault((c, arm), [0, 0.0])
                    s[0] += n - 1 - n_prompt
                    s[1] += ms
        cats = sorted({c for c, _ in acc if c != "overall"}) + ["overall"]
        lines += [f"\n{label} (t/s by --rows {a.rows} --draft {a.draft})", "| arm | " + " | ".join(cats) + " |",
                  "|---|" + "---:|" * len(cats)]
        for arm in arms:
            lines.append(f"| {arm} | " + " | ".join(f"{1000.0 * acc[(c, arm)][0] / acc[(c, arm)][1]:.1f}"
                                                    for c in cats) + " |")
        for arm, h in taken.items():
            tot = sum(h)
            lines.append(f"{arm}'s K: " + ", ".join(f"{k} {100 * v / tot:.1f} %" for k, v in enumerate(h) if v))
    text = "\n".join(lines)
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text + "\n")


def run_walk(a) -> None:
    rows_out = []
    arms = [("chain", 3), ("tree", 3), *ARMS]
    for path in a.files:
        rows = block_rows(path)
        label = a.label.get(path, os.path.basename(path).removesuffix(".safetensors"))
        acc = {}
        for cat, ids, chain, cand, logp, n_prompt, n in texts(path, a):
            for arm in arms:
                if arm[0] == "chain" and arm[1] > rows:
                    continue
                for start in range(min(a.starts, n - 1 - n_prompt)):
                    ids_n, rounds = walk_one(chain, cand, logp, ids, n_prompt, n, arm, rows, start)
                    for c in (cat, "overall"):
                        s = acc.setdefault((c, arm), [0, 0])
                        s[0] += ids_n
                        s[1] += rounds
        rows_out.append((label, acc))
    cats = sorted({c for _, acc in rows_out for c, _ in acc if c != "overall"}) + ["overall"]
    lines = ["| arm | " + " | ".join(cats) + " |", "|---|" + "---:|" * len(cats)]
    for label, acc in rows_out:
        for arm in arms:
            if (cats[-1], arm) not in acc:
                continue
            cells = [f"{acc[(c, arm)][0] / acc[(c, arm)][1]:.2f}" if (c, arm) in acc else "" for c in cats]
            lines.append(f"| {label} {arm[0]} {arm[1]} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text + "\n")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--kind", choices=("dflash2", "dspine"), required=True)
    d.add_argument("--drafter", required=True, help="the drafter's snapshot (DSpine: always the bf16 checkpoint)")
    d.add_argument("--tensors", default=None, help="DSpine: an int4 export whose backbone replaces the checkpoint's")
    d.add_argument("--target", required=True)
    d.add_argument("--dumps", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--device", default="cpu")
    d.add_argument("--batch", type=int, default=64)
    d.add_argument("--tables", default=None, help="DSpine: TG / TSV cache file")
    w = sub.add_parser("walk")
    w.add_argument("files", nargs="+")
    w.add_argument("--labels", default="", help="comma-separated labels, one a file")
    w.add_argument("--md", default=None)
    w.add_argument("--policy", default=None, help="LIST:MS,... (chain7, tree7, tree15, ...): the policy arm's table")
    w.add_argument("--rows", default=None, help="M:MS,...: the verify lists' ms by rows (with --draft: the K policies)")
    w.add_argument("--draft", default=None, help="K:MS,...: the draft pass's ms at up to K drafts")
    fit = sub.add_parser("fit")
    fit.add_argument("files", nargs="+")
    for x in (w, fit):
        x.add_argument("--noise", choices=("on", "off"), default="on")
    w.add_argument("--sharp", default=None, help="B, or greedy:B,sampled:B by the file's name")
    w.add_argument("--starts", type=int, default=1, help="walk each text from its first N positions")
    a = ap.parse_args()
    if a.cmd == "draft":
        run_draft(a)
    elif a.cmd == "fit":
        run_fit(a)
    else:
        labels = [x for x in a.labels.split(",") if x]
        a.label = dict(zip(a.files, labels))
        run_costs(a) if a.rows else run_policy(a) if a.policy else run_walk(a)


if __name__ == "__main__":
    main()
