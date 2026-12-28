# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the b70-inference-server authors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing permissions and limitations under the
# License.
#
# A transformers (5.x) port of Bienenelfe 1.1 (model_type `kolibri1_1`), written for b70-inference-server
# so that AutoRound can quantise it. Source of the semantics: Aleph Alpha's vLLM plugin
# `aleph-alpha-inference` 3.0.0 (https://github.com/Aleph-Alpha/aleph-alpha-inference, Apache-2.0,
# Copyright 2026 Aleph Alpha GmbH): `bienenelfe1.py` (the dense prefix, the MoE, the sliding layers),
# `model/vllm_model.py` and `model/vllm_shared_kv.py` (the sparse layers and their K/V sharing) and
# the kernels the sparse layers run (indexed_attention.py). Everything Kolibri 1 has is
# third_party/kolibri1/modeling_kolibri1.py, imported.
"""Bienenelfe 1.1 for transformers 5.x: Kolibri 1 with three changes.

  dense      `mlp_only_layers` (0, 1) run a SwiGLU MLP `mlp.{gate,up,down}_proj` of width
             `mlp_only_intermediate_size` (3584) in place of the MoE block; no router, no experts.
  sparse     the `indexed_attention` layers (every 5th) are Kolibri 1's full layers (no window, no
             positional encoding, q/k RMSNorm per head) made sparse: K and V are NVFP4 (kv_cache_qat)
             and each query attends only the keys indexed_attention.select gives it.
  KV sharing `kv_source_layers[i] != i`: sparse layer i has only q_proj / q_norm / o_proj and attends
             layer kv_source_layers[i]'s K/V (and that layer's routing keys and block summaries).

Cross-layer state (a consumer's K/V, a non-index layer's pool) is handed over in two ways. With a
cache (generation), the owner's K/V is read from the owner's cache layer. Without one, the owner puts
its bf16 K/V and an index layer its pool into a store keyed by the row's token ids (`kv_rows`, which
the model passes to every layer), and the readers take them from there. AutoRound runs the decoder
layers one at a time over cached inputs - layer 9 never sees layer 4's input - and replays the
`kv_rows` keyword it captured from the first layer with each sample, so the store gives layer 9 the K/V
layer 4 computed for the same rows (the last pass of layer 4, i.e. its quantised weights). The store is
emptied at the start of every model forward; a reader whose rows are not in it raises.

A tuning run resumed after layer 4 has the store empty. With KOLIBRI1_1_STORE_DIR set, `store_dump` (called
by the quantizer repo's tools/quantize/kolibri/autoround_run.py as each layer is recorded done) writes a layer's entries to
`<dir>/<kind>-<layer>.pt`, and a reader that misses its rows loads them from there.

Names match the checkpoint: Kolibri 1's, minus `self_attn.{k,v}_proj` and `self_attn.k_norm` on the
K/V-reading layers and the router / experts on the dense layers, plus `mlp.{gate,up,down}_proj` there.
The sparse layers carry no extra weights: the routing reuses the attention's own queries and keys.
"""

import copy
import hashlib
import os
import threading
import uuid

import torch
import torch.nn.functional as F
from torch import nn

from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from .configuration_kolibri1_1 import Kolibri1_1Config
from .indexed_attention import nvfp4_round, select
from .modeling_kolibri1 import (Kolibri1Attention, Kolibri1MLP, Kolibri1MoeHolder, Kolibri1PreTrainedModel,
                                Kolibri1RMSNorm, Kolibri1RotaryEmbedding, Kolibri1SparseMoeBlock, repeat_kv)

# store id -> {(kind, layer, row key): value}; module attributes hold the id (a string survives deepcopy)
_STORES: dict = {}
_LOCK = threading.Lock()     # store_dump runs on AutoRound's background writer while the next layer runs


def row_keys(kv_rows, batch: int) -> list:
    """One key per batch row: the sha256 of its token ids, or its index when there are none."""
    if kv_rows is None:
        return [f"row {b}" for b in range(batch)]
    rows = kv_rows.detach().to("cpu", torch.int64).contiguous()
    return [hashlib.sha256(r.numpy().tobytes()).hexdigest() for r in rows]


@torch.compiler.disable
def store_put(store_id: str, kind: str, layer: int, keys: list, values: list) -> None:
    with _LOCK:
        st = _STORES.setdefault(store_id, {})
        for key, v in zip(keys, values):
            st[(kind, layer, key)] = v


@torch.compiler.disable
def store_get(store_id: str, kind: str, layer: int, keys: list) -> list:
    with _LOCK:
        st = _STORES.setdefault(store_id, {})
        missing = [k for k in keys if (kind, layer, k) not in st]
        path = os.path.join(os.environ.get("KOLIBRI1_1_STORE_DIR", ""), f"{kind}-{layer}.pt")
        if missing and os.environ.get("KOLIBRI1_1_STORE_DIR") and os.path.exists(path):
            st.update({(kind, layer, k): v for k, v in torch.load(path, weights_only=True).items()})
            missing = [k for k in keys if (kind, layer, k) not in st]
    if missing:
        raise RuntimeError(f"Kolibri1_1: the {kind} of layer {layer} for {len(missing)} of these rows was never "
                           f"computed - layer {layer} must run on the same rows first (a run resumed past it needs "
                           "KOLIBRI1_1_STORE_DIR with its dump)")
    return [st[(kind, layer, k)] for k in keys]


def store_dump(layer: int, directory: str) -> list:
    """Writes every store entry of `layer` (all stores, both kinds) to <directory>/<kind>-<layer>.pt, each file
    whole or not at all. Returns the files written."""
    written = []
    for kind in ("kv", "pool"):
        with _LOCK:
            entries = {key: v for st in _STORES.values() for (k, l, key), v in st.items() if k == kind and l == layer}
        if entries:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"{kind}-{layer}.pt")
            torch.save(entries, path + ".tmp")
            os.replace(path + ".tmp", path)
            written.append(path)
    return written


def cache_view(config: Kolibri1_1Config):
    """The config transformers' DynamicCache is built from: the sparse layers keep every position, as
    "full_attention" layers do (DynamicCache knows no "indexed_attention")."""
    c = copy.copy(config)
    c.layer_types = ["sliding_attention" if t == "sliding_attention" else "full_attention" for t in config.layer_types]
    return c


class Kolibri1_1IndexedAttention(nn.Module):
    """A sparse layer: NoPE, no window, NVFP4 K/V, per-row key selection; reads another layer's K/V
    when kv_source_layers says so."""

    def __init__(self, config: Kolibri1_1Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_groups = self.num_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.kv_source = config.kv_source_layers[layer_idx]
        self.owns_kv = self.kv_source == layer_idx
        self.read_later = layer_idx in config.kv_source_layers[layer_idx + 1:]    # its K/V go to the store
        self.is_index = layer_idx in config.index_layers
        self.pool_source = max(i for i in config.index_layers if i <= layer_idx)
        self.store_id = ""                           # set by Kolibri1_1Model
        H, d, Hkv = config.hidden_size, self.head_dim, config.num_key_value_heads
        self.q_proj = nn.Linear(H, self.num_heads * d, bias=False)
        self.o_proj = nn.Linear(self.num_heads * d, H, bias=False)
        self.q_norm = Kolibri1RMSNorm(d, eps=config.rms_norm_eps)
        if self.owns_kv:
            self.k_proj = nn.Linear(H, Hkv * d, bias=False)
            self.v_proj = nn.Linear(H, Hkv * d, bias=False)
            self.k_norm = Kolibri1RMSNorm(d, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, kv_rows=None,
                **kwargs):
        B, T, _ = hidden_states.shape
        d, c = self.head_dim, self.config
        q = self.q_norm(self.q_proj(hidden_states).view(B, T, -1, d)).transpose(1, 2)
        keys = row_keys(kv_rows, B)
        if self.owns_kv:
            k = self.k_norm(self.k_proj(hidden_states).view(B, T, -1, d)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(B, T, -1, d).transpose(1, 2)
            if cache is not None:
                k, v = cache.update(k, v, self.layer_idx)
            elif self.read_later:
                store_put(self.store_id, "kv", self.layer_idx, keys,
                          [(k[b].detach().cpu(), v[b].detach().cpu()) for b in range(B)])
        elif cache is not None:
            k, v = cache.layers[self.kv_source].keys, cache.layers[self.kv_source].values
        else:
            kv = store_get(self.store_id, "kv", self.kv_source, keys)
            k = torch.stack([x[0] for x in kv]).to(q.device)
            v = torch.stack([x[1] for x in kv]).to(q.device)
        K = k.shape[2]
        past = K - T
        kq, vq = nvfp4_round(k), nvfp4_round(v)
        qr = nvfp4_round(q[:, : c.index_num_heads]).float()
        pools = None if self.is_index else store_get(self.store_id, "pool", self.pool_source, keys)
        if attention_mask is not None:
            if attention_mask.dim() != 2 or attention_mask.shape[1] < K:
                raise ValueError("Kolibri1_1: attention_mask must be the 2D [batch, keys] padding mask")
            attention_mask = attention_mask[:, attention_mask.shape[1] - K:].to(q.device).bool()
        q_pos = past + torch.arange(T, device=q.device)
        ok = torch.zeros(B, 1, T, K, dtype=torch.bool, device=q.device)
        new_pools = []
        for b in range(B):
            # keys are counted by the valid (unpadded) positions: key j of the row is its j-th valid key
            cols = (torch.arange(K, device=q.device) if attention_mask is None
                    else torch.nonzero(attention_mask[b]).flatten())
            hi = torch.searchsorted(cols, q_pos, right=True)
            vis, pool = select(qr[b], kq[b, 0, cols].float(), k[b, 0, cols].float(), hi, c,
                               pool=None if pools is None else pools[b], source=self.is_index)
            ok[b, 0][:, cols] = vis
            new_pools.append(None if pool is None else pool.cpu())
        if self.is_index:
            store_put(self.store_id, "pool", self.layer_idx, keys, new_pools)
        kk = repeat_kv(kq, self.num_key_value_groups)
        vv = repeat_kv(vq, self.num_key_value_groups)
        if (getattr(c, "_attn_implementation", None) or "eager") == "eager":
            w = torch.matmul(q, kk.transpose(2, 3)) * self.scaling
            w = w + torch.where(ok, 0.0, torch.finfo(w.dtype).min).to(w.dtype)
            w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
            o = torch.matmul(w, vv)
        else:
            o = F.scaled_dot_product_attention(q, kk, vv, attn_mask=ok, scale=self.scaling)
        o = o.transpose(1, 2).reshape(B, T, -1).contiguous()
        return self.o_proj(o)


class Kolibri1_1DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Kolibri1_1Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_type = config.layer_types[layer_idx]
        self.self_attn = (Kolibri1_1IndexedAttention(config, layer_idx) if config.is_sparse(layer_idx)
                          else Kolibri1Attention(config, layer_idx))
        self.dense = layer_idx in config.mlp_only_layers
        if self.dense:
            self.mlp = Kolibri1MLP(config.hidden_size, config.mlp_only_intermediate_size)
        else:
            self.mlp = Kolibri1SparseMoeBlock(config)
            self.moe = Kolibri1MoeHolder(config.num_experts)
        H, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = Kolibri1RMSNorm(H, eps)
        self.post_attn_norm = Kolibri1RMSNorm(H, eps)
        self.post_attention_layernorm = Kolibri1RMSNorm(H, eps)
        self.post_ffn_norm = Kolibri1RMSNorm(H, eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None,
                use_cache=False, position_embeddings=None, kv_rows=None, **kwargs):
        x = self.input_layernorm(hidden_states)
        if isinstance(self.self_attn, Kolibri1_1IndexedAttention):
            a = self.self_attn(x, attention_mask=attention_mask, cache=cache, kv_rows=kv_rows)
        else:
            a = self.self_attn(x, position_embeddings, attention_mask=attention_mask, cache=cache)
        hidden_states = hidden_states + self.post_attn_norm(a)
        x = self.post_attention_layernorm(hidden_states)
        m = self.mlp(x) if self.dense else self.mlp(x, self.moe.router.expert_bias)
        return hidden_states + self.post_ffn_norm(m)


class Kolibri1_1PreTrainedModel(Kolibri1PreTrainedModel):
    config_class = Kolibri1_1Config
    config: Kolibri1_1Config
    _no_split_modules = ["Kolibri1_1DecoderLayer"]


class Kolibri1_1Model(Kolibri1_1PreTrainedModel):
    def __init__(self, config: Kolibri1_1Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([Kolibri1_1DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Kolibri1RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Kolibri1RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.store_id = uuid.uuid4().hex
        for layer in self.layers:
            if isinstance(layer.self_attn, Kolibri1_1IndexedAttention):
                layer.self_attn.store_id = self.store_id
        self.post_init()

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=cache_view(self.config))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, cache=None, **kwargs):
        cache = cache if cache is not None else past_key_values   # generate() says `cache` on transformers >= 5.2x, `past_key_values` before
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of input_ids / inputs_embeds")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if use_cache and cache is None:
            cache = self.new_cache()
        _STORES.pop(self.store_id, None)
        kv_rows = input_ids if cache is None else None
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past)[None]
        h = inputs_embeds
        pe = self.rotary_emb(h, position_ids)
        for layer in self.layers[: self.config.num_hidden_layers]:
            h = layer(h, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                      use_cache=use_cache, position_embeddings=pe, kv_rows=kv_rows)
        _STORES.pop(self.store_id, None)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(h), cache=cache if use_cache else None)


class Kolibri1_1ForCausalLM(Kolibri1_1PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {}

    def __init__(self, config: Kolibri1_1Config):
        super().__init__(config)
        self.model = Kolibri1_1Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs):
        # generate() would build DynamicCache(config=self.config), which knows no "indexed_attention"
        if model_kwargs.get("cache") is None and generation_config.use_cache is not False:
            model_kwargs["cache"] = self.model.new_cache()
        return super()._prepare_cache_for_generation(generation_config, model_kwargs, *args, **kwargs)

    def head(self, h: torch.Tensor) -> torch.Tensor:
        """lm_head with config.head_dtype ("float32": fp32 operands and logits; else the model dtype)."""
        if getattr(self.config, "head_dtype", None) in ("float32", "fp32", torch.float32):
            return F.linear(h.float(), self.lm_head.weight.float())
        return self.lm_head(h)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, cache=None, **kwargs):
        cache = cache if cache is not None else past_key_values
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                         cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache)
        h = out.last_hidden_state
        sl = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.head(h[:, sl, :])
        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=out.cache)


__all__ = ["Kolibri1_1ForCausalLM", "Kolibri1_1Model", "Kolibri1_1PreTrainedModel"]
