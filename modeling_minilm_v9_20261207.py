"""modeling_minilm_v9_20261207 — V9-rebuild 的 HuggingFace 建模代码。

修复首版 V9 的类名坑：config 声明 MiniLMV9ForCausalLM / model_type=minilm_v9，
但导出目录里却放 V8 的 modeling_minilm_v8.py（只有 MiniLMV8ForCausalLM），
导致 from_pretrained 失败。本文件提供真正的 MiniLMV9ForCausalLM。

严格对齐训练模型（model_v9_20261207.py），保证 HF 权重逐 tensor 可直接加载：
  - 权重名完全一致：embed_tokens / blocks.*.attn.qkv.{q,k,v} / ... / hc.* / lm_head
  - RoPE 用相同的 interleaved 实现（偶/奇维配对），不是 V8 的 rotate_half
  - 无 MTP
严格规避 meta-init 坑：
  - 全模型不使用 persistent=False buffer；cos/sin、reserved mask 每次前向动态现算。
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
try:
    from transformers.cache_utils import DynamicCache
except Exception:                                    # 老版本无此模块
    DynamicCache = None

from configuration_minilm_v9_20261207 import MiniLMV9Config, V9_RESERVED_START


def _past_to_list(past):
    """把 HF 传来的 past（tuple / DynamicCache / None）统一成 [(k,v), ...] 或 None。"""
    if past is None:
        return None, False
    if isinstance(past, (list, tuple)):
        return (list(past) if len(past) else None), False
    if DynamicCache is not None and isinstance(past, DynamicCache):
        try:
            n = past.get_seq_length()
        except Exception:
            n = 0
        if n == 0:
            return None, True
        kc = getattr(past, "key_cache", None) or getattr(past, "layers", None)
        layers = []
        try:
            for i in range(len(past.key_cache)):
                layers.append((past.key_cache[i], past.value_cache[i]))
        except Exception:
            return None, True
        return layers, True
    return None, False


def _list_to_cache(layers):
    """直接返回 tuple 形式的 past（HF generate 兼容 legacy tuple API，跨版本最稳）。"""
    return tuple(layers) if layers else None


# ---------------------------------------------------------------- 基础件
class V9RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(dtype)


def _rope_cos_sin(position_ids, head_dim, theta, dtype):
    """按 position_ids 现算 (B,T,hd/2)，与训练版 rope_cos_sin 同公式（interleaved）。"""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=position_ids.device).float()
                           / head_dim))
    freqs = torch.outer(position_ids.float().reshape(-1), inv)     # (B*T, hd/2)
    freqs = freqs.view(*position_ids.shape, -1)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def _apply_rope(x, cos, sin):
    """x: (B,H,T,hd); cos/sin: (B,T,hd/2)。与训练版 apply_rope 逐位一致。"""
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x2 * cos + x1 * sin
    return out


# ---------------------------------------------------------------- 注意力
class V9Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.qkv = nn.Module()                       # 命名容器 -> state_dict 键 blocks.*.attn.qkv.q
        self.qkv.q = nn.Linear(cfg.hidden_size, self.n_head * self.hd, bias=False)
        self.qkv.k = nn.Linear(cfg.hidden_size, self.n_kv * self.hd, bias=False)
        self.qkv.v = nn.Linear(cfg.hidden_size, self.n_kv * self.hd, bias=False)
        self.o = nn.Linear(self.n_head * self.hd, cfg.hidden_size, bias=False)
        self.q_norm = V9RMSNorm(self.hd, cfg.rms_norm_eps) if cfg.use_qk_norm else None
        self.k_norm = V9RMSNorm(self.hd, cfg.rms_norm_eps) if cfg.use_qk_norm else None

    def forward(self, x, cos, sin, past=None, use_cache=False):
        B, T, _ = x.shape
        q = self.qkv.q(x).view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = self.qkv.k(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.qkv.v(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        # present 保存未 repeat 的 k/v（GQA 的 kv 头），供下一步 past 使用
        k_store, v_store = k, v
        if past is not None:
            pk, pv = past
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            k_store = k
            v_store = v
        kv_len = k.size(2)
        g = self.n_head // self.n_kv
        if g > 1:
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)
        # 因果 mask（含 past 偏移）
        attn_mask = None
        past_len = kv_len - T
        if T > 1 or past_len > 0:
            need = torch.ones(T, kv_len, dtype=torch.bool, device=x.device).triu(diagonal=past_len + 1)
            attn_mask = torch.zeros(T, kv_len, dtype=q.dtype, device=q.device).masked_fill(
                need, torch.finfo(q.dtype).min)[None, None, :, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        present = (k_store, v_store) if use_cache else None
        return self.o(y), present


# ---------------------------------------------------------------- FFN / Block / HC
class V9MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_size
        self.gate = nn.Linear(h, cfg.intermediate_size, bias=False)
        self.up = nn.Linear(h, cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, h, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class V9Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = V9RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = V9Attention(cfg)
        self.ffn_norm = V9RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = V9MLP(cfg)

    def forward(self, x, cos, sin, past=None, use_cache=False):
        y, present = self.attn(self.attn_norm(x), cos, sin, past, use_cache)
        x = x + y
        x = x + self.mlp(self.ffn_norm(x))
        return x, present


class V9HyperConnect(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        s = cfg.hc_num_streams
        self.s = s
        self.w_in = nn.Parameter(torch.tensor([1.0] + [0.0] * (s - 1)))
        self.w_out = nn.Parameter(torch.tensor([1.0, 1.0] + [0.0] * (2 * (s - 1))))

    def forward(self, hs, layer_fn):
        x = sum(w * h for w, h in zip(self.w_in, hs))
        y, present = layer_fn(x)
        outs = [hs[0] + self.w_out[0] * y]
        for i in range(1, self.s):
            outs.append(self.w_out[2 * i] * hs[i] + self.w_out[2 * i + 1] * y)
        return outs, present


# ---------------------------------------------------------------- 主模型
class MiniLMV9ForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniLMV9Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = False

    def __init__(self, config: MiniLMV9Config):
        super().__init__(config)
        cfg = config
        h = cfg.hidden_size
        self.embed_tokens = nn.Embedding(cfg.vocab_size, h)
        self.blocks = nn.ModuleList([V9Block(cfg) for _ in range(cfg.num_hidden_layers)])
        if cfg.use_hyper_connections:
            self.hc = nn.ModuleList([V9HyperConnect(cfg) for _ in range(cfg.num_hidden_layers)])
        self.final_norm = V9RMSNorm(h, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(h, cfg.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, emb):
        self.embed_tokens = emb

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, head):
        self.lm_head = head

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=False, labels=None, **kwargs):
        cfg = self.config
        B, T = input_ids.shape
        past_list, past_is_cache = _past_to_list(past_key_values)
        if position_ids is None:
            p = past_list[0][0].size(2) if past_list else 0
            position_ids = torch.arange(p, p + T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        compute_dtype = self.embed_tokens.weight.dtype
        cos, sin = _rope_cos_sin(position_ids, cfg.head_dim, cfg.rope_theta, compute_dtype)
        h = self.embed_tokens(input_ids)
        presents = []
        if cfg.use_hyper_connections:
            hs = [h] + [torch.zeros_like(h) for _ in range(cfg.hc_num_streams - 1)]
            for i, (blk, hc) in enumerate(zip(self.blocks, self.hc)):
                past_i = past_list[i] if past_list else None
                def layer_fn(x, _blk=blk, _past=past_i):
                    return _blk(x, cos, sin, _past, use_cache)
                hs, present = hc(hs, layer_fn)
                presents.append(present)
            h_main = sum(hs)
        else:
            for i, blk in enumerate(self.blocks):
                past_i = past_list[i] if past_list else None
                h, present = blk(h, cos, sin, past_i, use_cache)
                presents.append(present)
            h_main = h
        logits = self.lm_head(self.final_norm(h_main))
        # 动态屏蔽预留槽（不依赖 buffer，免疫 meta-init）
        idx = torch.arange(logits.size(-1), device=logits.device)
        logits = logits.masked_fill((idx >= V9_RESERVED_START)[None, None, :], float("-inf"))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   labels.reshape(-1), ignore_index=-100)
        if use_cache and any(p is not None for p in presents):
            past_out = _list_to_cache(presents)
        else:
            past_out = None
        out = CausalLMOutputWithPast(loss=loss, logits=logits,
                                     past_key_values=past_out)
        return out

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, **kwargs):
        # transformers 5.x 第一步会传入"空 DynamicCache"（truthy），不能只判断 if past_key_values，
        # 否则会把整段 prompt 截成最后一个 token（无上下文解码 -> 乱码）。以真实缓存长度为判据。
        has_past = False
        if past_key_values is not None:
            try:
                if hasattr(past_key_values, "get_seq_length"):
                    has_past = past_key_values.get_seq_length() > 0
                else:
                    has_past = len(past_key_values) > 0
            except Exception:
                has_past = False
        if has_past:
            input_ids = input_ids[:, -1:]
        return {"input_ids": input_ids,
                "past_key_values": past_key_values if has_past else None,
                "use_cache": kwargs.get("use_cache", True)}
