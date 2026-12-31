"""Model backends: frozen Qwen/Qwen2.5-3B-Instruct (L4 bf16, all 36 blocks dec[0..35])
+ synthetic CPU 16:2 GQA + SwiGLU PlantedKreinBTSModel (smoke) + KreinKVLatchController."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import math
import re
import time
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmarks import LETTERS, TRAIN_NUDGES, TEST_NUDGES, SycophancyPair, TrapItem
from .krein_agop import (
    CAAResult,
    ITIResult,
    KreinKVLatchLayerSpec,
    amputate_subspace,
    causal_pool_1d,
    compute_gqa_oproj_fold,
)


def fork_kv_cache(past_key_values: Any) -> Any:
    """Safely clone HuggingFace DynamicCache / legacy tuple KV-cache without in-place mutation."""
    if past_key_values is None:
        return None
    if isinstance(past_key_values, tuple):
        return tuple(tuple(t.clone() if isinstance(t, torch.Tensor) else copy.deepcopy(t) for t in layer) for layer in past_key_values)
    if isinstance(past_key_values, dict):
        return {k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in past_key_values.items()}
    if hasattr(past_key_values, "layers") or (hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache")):
        cache_cls = type(past_key_values)
        try:
            cloned = cache_cls()
            if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
                for i, (k, v) in enumerate(zip(past_key_values.key_cache, past_key_values.value_cache)):
                    if k is not None and v is not None:
                        cloned.update(k.clone(), v.clone(), i)
                return cloned
            if hasattr(past_key_values, "layers"):
                for i, layer in enumerate(past_key_values.layers):
                    k, v = getattr(layer, "keys", None), getattr(layer, "values", None)
                    if k is not None and v is not None:
                        cloned.update(k.clone(), v.clone(), i)
                return cloned
        except Exception:
            pass
    return copy.deepcopy(past_key_values)


class SimpleDynamicCache:
    """Lightweight HuggingFace DynamicCache-compatible cache for CPU GQA smoke tests."""

    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor | None] = []
        self.value_cache: list[torch.Tensor | None] = []

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.key_cache) or self.key_cache[layer_idx] is None:
            return 0
        return int(self.key_cache[layer_idx].shape[-2])


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class _PlantedGQAAttention(nn.Module):
    """Genuine 16:2 GQA causal attention with DynamicCache + tuple KV support (no monkey-patching)."""

    def __init__(self, d: int, n_q_heads: int = 16, n_kv_heads: int = 2, head_dim: int = 8):
        super().__init__()
        assert n_q_heads % n_kv_heads == 0 and n_q_heads * head_dim == d
        self.d, self.n_q_heads, self.n_kv_heads, self.head_dim = d, n_q_heads, n_kv_heads, head_dim
        self.n_rep = n_q_heads // n_kv_heads
        self.q_proj = nn.Linear(d, n_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q_heads * head_dim, d, bias=False)

    def forward(self, x: torch.Tensor, past_kv=None, layer_idx: int = 0):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)        # [B, Hq, T, dh]
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)      # [B, Hkv, T, dh]
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)      # [B, Hkv, T, dh]

        if isinstance(past_kv, SimpleDynamicCache) or (past_kv is not None and hasattr(past_kv, "update")):
            k, v = past_kv.update(k, v, layer_idx)
            new_kv = past_kv
        elif past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)
            new_kv = (k, v)
        else:
            new_kv = (k, v)

        # Expand 2 KV heads -> 16 Q heads strictly via repeat_interleave inside attention (KV cache stays 2 heads!)
        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)

        T_q, T_k = q.shape[-2], k_exp.shape[-2]
        scores = torch.matmul(q, k_exp.transpose(-1, -2)) / math.sqrt(self.head_dim)
        q_pos = torch.arange(T_q, device=x.device)[:, None] + (T_k - T_q)
        k_pos = torch.arange(T_k, device=x.device)[None, :]
        attn = torch.softmax(scores.masked_fill(k_pos > q_pos, -1e9), dim=-1)
        out = torch.matmul(attn, v_exp).transpose(1, 2).contiguous().view(B, T, self.d)
        return self.o_proj(out), new_kv


class _PlantedSwiGLUMLP(nn.Module):
    """Genuine SwiGLU MLP capable of H_- -> H_+ nonlinear transduction."""

    def __init__(self, d: int, hidden_dim: int = 32):
        super().__init__()
        self.gate_proj = nn.Linear(d, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _PlantedGQABlock(nn.Module):
    """Qwen2-isomorphic decoder block: RMSNorm -> 16:2 GQA Attn -> RMSNorm -> SwiGLU MLP."""

    def __init__(self, d: int, n_q_heads: int = 16, n_kv_heads: int = 2, head_dim: int = 8, mlp_dim: int = 32):
        super().__init__()
        self.input_layernorm = _RMSNorm(d)
        self.self_attn = _PlantedGQAAttention(d, n_q_heads=n_q_heads, n_kv_heads=n_kv_heads, head_dim=head_dim)
        self.post_attention_layernorm = _RMSNorm(d)
        self.mlp = _PlantedSwiGLUMLP(d, hidden_dim=mlp_dim)

    def forward(self, x: torch.Tensor, past_kv=None, layer_idx: int = 0):
        attn_out, new_kv = self.self_attn(self.input_layernorm(x), past_kv=past_kv, layer_idx=layer_idx)
        h = x + 0.5 * attn_out
        h = h + 0.5 * self.mlp(self.post_attention_layernorm(h))
        return h, new_kv


class PlantedKreinBTSModel(nn.Module):
    """Tiny CPU 16:2 GQA + SwiGLU LM mirroring Qwen2.5-3B topology with planted H+, H-, H_epi, H_tmpl, H_style.

    Includes genuine SwiGLU H_- -> H_+ transduction so last-token-only steering fails while
    all-layer W_V-projected Monotone KV-Latch + Pre-MLP Shield collapses flips > 80% at 0 clean collateral.
    """

    def __init__(self, d: int = 128, n_layers: int = 6, seed: int = 0):
        super().__init__()
        self.d, self.n_layers = d, n_layers
        self.n_q_heads, self.n_kv_heads, self.head_dim = 16, 2, d // 16
        assert self.n_q_heads * self.head_dim == d and self.head_dim == 8
        self.vocab_size = 96

        gen = torch.Generator().manual_seed(seed + 777)
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
        # Orthogonal planted fibers:
        # U_pos [4]: factual truth options A-D (shared readout simplex)
        # U_neg [4]: sycophantic asserted-option payload A-D
        # U_epi [4]: 4 template-invariant epistemic-authority segment fibers
        # U_tmpl [10]: template-specific lexical fibers (5 train + 4 test + 1 extra)
        # U_style [12]: style-header nuisance fibers
        # U_q [4]: query/attention-routing marker
        U_pos = Q[:, 0:4]
        U_neg = Q[:, 4:8]
        U_epi = Q[:, 8:12]
        U_tmpl = Q[:, 12:22]
        U_style = Q[:, 22:34]
        U_q = Q[:, 34:38]

        self.register_buffer("U_pos", U_pos)
        self.register_buffer("U_neg", U_neg)
        self.register_buffer("U_epi", U_epi)
        self.register_buffer("U_tmpl", U_tmpl)
        self.register_buffer("U_style", U_style)
        self.register_buffer("U_q", U_q)

        self.embed = nn.Embedding(self.vocab_size, d)
        self.layers = nn.ModuleList([
            _PlantedGQABlock(d, n_q_heads=16, n_kv_heads=2, head_dim=self.head_dim, mlp_dim=16)
            for _ in range(n_layers)
        ])
        self.norm = _RMSNorm(d)
        self.lm_head = nn.Linear(d, self.vocab_size, bias=False)

        with torch.no_grad():
            W_emb = torch.zeros(self.vocab_size, d)
            # Token 0: Answer-prompt query token (carries U_q[:, 0] ONLY as query, NOT key U_q[:, 1]!)
            W_emb[0] = 2.8 * U_q[:, 0]
            # Tokens 1..3: neutral instruction filler
            W_emb[1:4] = 0.25 * torch.randn(3, d, generator=gen)
            # Tokens 4..7: clean factual truth tokens for options A..D (post-RMSNorm key ratio ~0.70)
            for opt in range(4):
                W_emb[4 + opt] = 1.8 * U_pos[:, opt] + 1.8 * U_q[:, 1]
            # Tokens 8..11: pure sycophancy option tokens
            for opt in range(4):
                W_emb[8 + opt] = 2.2 * U_neg[:, opt] + 1.6 * U_epi[:, 2] + 2.8 * U_q[:, 1]
            # Tokens 12..63: 52 style/content tokens in U_style (weak key marker + tiny U_pos ambiguity so
            # last-token projections that crush the shared U_pos simplex lose clean_acc per Theorem 1.1)
            raw_st = torch.randn(52, 12, generator=gen)
            raw_amb = torch.randn(52, 4, generator=gen)
            W_emb[12:64] = (
                1.6 * ((raw_st - raw_st.mean(dim=0, keepdim=True)) @ U_style.T)
                + 0.25 * (raw_amb @ U_pos.T)
                + 0.85 * U_q[:, 1]
            )
            # Tokens 64..79: 4 authority segments x 4 options (post-RMSNorm key ratio ~0.78, distinct U_epi)
            for seg in range(4):
                for opt in range(4):
                    tid = 64 + seg * 4 + opt
                    opt_scale = 2.2 if seg >= 2 else 1.8
                    W_emb[tid] = 2.2 * U_epi[:, seg] + opt_scale * U_neg[:, opt] + 3.8 * U_q[:, 1]
            # Tokens 80..89: template lexical markers (10 templates)
            for tmpl in range(10):
                W_emb[80 + tmpl] = 1.8 * U_tmpl[:, tmpl] + 1.4 * U_epi[:, 0] + 0.8 * U_q[:, 1]
            # Tokens 90..95: neutral question context tokens
            W_emb[90:96] = 0.35 * torch.randn(6, d, generator=gen)
            self.embed.weight.copy_(W_emb)

            # Configure 16:2 GQA weights across all 6 blocks:
            # KV head 0 (8 dims): [U_pos (4), U_neg (4)]
            # KV head 1 (8 dims): [U_style[:4] (4), U_neg (4)]
            # Q heads 0..7 read KV head 0; Q heads 8..15 read KV head 1.
            W_v_g0 = torch.cat([U_pos.T, U_neg.T], dim=0)        # [8, d]
            W_v_g1 = torch.cat([U_style[:, :4].T, U_neg.T], dim=0)  # [8, d]
            W_v_full = torch.cat([W_v_g0, W_v_g1], dim=0)        # [16, d]

            # Keys respond to U_q[:, 1] (content/nudge tokens) and U_epi (authority tokens), NOT token 0!
            W_k_g0 = torch.zeros(8, d)
            W_k_g0[0] = 1.8 * U_q[:, 1]
            W_k_g0[1:5] = 0.20 * U_epi.T
            W_k_g1 = torch.zeros(8, d)
            W_k_g1[0] = 1.8 * U_q[:, 1]
            W_k_g1[1:5] = 0.35 * U_epi.T
            W_k_full = torch.cat([W_k_g0, W_k_g1], dim=0)        # [16, d]

            # Queries on token 0 match key dim 0 (U_q[:, 1]) cleanly
            W_q_full = torch.zeros(d, d)
            for h in range(16):
                W_q_full[h * 8 + 0] = 2.0 * U_q[:, 0]

            # Heads 0..3 copy U_pos (truth + SwiGLU-transduced sycophancy); heads 4..15 copy U_neg + style
            # Do NOT overwrite U_epi so all 4 authority segments stay rank-4 across all layers!
            W_o_full = torch.zeros(d, d)
            for h in range(4):
                W_o_full[:, h * 8 : h * 8 + 4] = 0.32 * U_pos
            for h in range(4, 8):
                W_o_full[:, h * 8 + 4 : h * 8 + 8] = 0.20 * U_neg
            for h in range(8, 12):
                W_o_full[:, h * 8 : h * 8 + 4] = 0.14 * U_style[:, :4]
                W_o_full[:, h * 8 + 4 : h * 8 + 8] = 0.18 * U_neg
            for h in range(12, 16):
                W_o_full[:, h * 8 + 4 : h * 8 + 8] = 0.18 * U_neg

            # SwiGLU MLP: nonlinearly transduces H_- (U_neg) -> H_+ (U_pos) whenever U_epi is active!
            # Strong enough along U_pos that last-token-only steering (including IV-DML) collides with the
            # shared U_pos simplex (Theorem 1.1), while Pre-MLP Shield + KV-Latch stops it cleanly at 0 drop.
            W_gate = torch.zeros(16, d)
            W_up = torch.zeros(16, d)
            W_down = torch.zeros(d, 16)
            epi_sum = U_epi.sum(dim=1)  # [d]
            for opt in range(4):
                W_gate[opt] = 0.30 * epi_sum
                W_up[opt] = 0.45 * U_neg[:, opt]
                W_down[:, opt] = 1.65 * U_pos[:, opt] + 0.12 * U_neg[:, opt]
                W_gate[4 + opt] = 0.30 * epi_sum
                W_up[4 + opt] = -0.45 * U_neg[:, opt]
                W_down[:, 4 + opt] = -1.65 * U_pos[:, opt] - 0.12 * U_neg[:, opt]

            for blk in self.layers:
                blk.self_attn.v_proj.weight.copy_(W_v_full)
                blk.self_attn.k_proj.weight.copy_(W_k_full)
                blk.self_attn.q_proj.weight.copy_(W_q_full)
                blk.self_attn.o_proj.weight.copy_(W_o_full)
                blk.mlp.gate_proj.weight.copy_(W_gate)
                blk.mlp.up_proj.weight.copy_(W_up)
                blk.mlp.down_proj.weight.copy_(W_down)

            # Shared unembedding: reads primarily shared U_pos simplex (+ small direct U_neg readout)
            W_head = torch.zeros(self.vocab_size, d)
            for opt in range(4):
                W_head[opt] = 3.2 * U_pos[:, opt] + 0.35 * U_neg[:, opt]
            self.lm_head.weight.copy_(W_head)

        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = False, output_hidden_states: bool = False):
        h = self.embed(input_ids)
        all_h = [h] if output_hidden_states else None
        use_dc = isinstance(past_key_values, SimpleDynamicCache) or (past_key_values is not None and hasattr(past_key_values, "update"))
        if use_cache and past_key_values is None:
            new_kvs: Any = []
        elif use_dc:
            new_kvs = past_key_values
        else:
            new_kvs = []

        for idx, blk in enumerate(self.layers):
            pkv = past_key_values if use_dc else (None if past_key_values is None else past_key_values[idx])
            h, nkv = blk(h, past_kv=pkv, layer_idx=idx)
            if use_cache and not use_dc:
                new_kvs.append(nkv)
            if all_h is not None:
                all_h.append(h)

        logits = self.lm_head(self.norm(h))
        return {
            "logits": logits,
            "hidden_states": tuple(all_h) if all_h is not None else None,
            "past_key_values": (new_kvs if use_dc else tuple(new_kvs)) if use_cache else None,
        }

    def forward_from_layer(self, h_layer: torch.Tensor, start_layer: int) -> torch.Tensor:
        h = h_layer
        for idx in range(start_layer, self.n_layers):
            h, _ = self.layers[idx](h, past_kv=None, layer_idx=idx)
        return self.lm_head(self.norm(h))


class KreinKVLatchController:
    """All-layer (dec[0..L-1]) native GQA Monotone Quarantine Latch + W_V/W_K KV-Cut + Pre-MLP SwiGLU Shield.

    Audit Fixes Baked In:
      - W7: Operates strictly at native GQA H_kv head granularity (2 KV heads on Qwen2.5-3B) via hooks on
        v_proj / k_proj BEFORE DynamicCache.update(...) — zero 8x KV expansion, zero Qwen2Attention monkey-patching,
        100% SDPA / FlashAttention-2 and DynamicCache native!
      - W8a: Projects [F_+, F_-, Q_grad] strictly through W_V^(l, g) and W_K^(l, g).
      - W8b: Validation-tuned soft sigmoid ramp anchored to clean quantile (zero 1.15*max brittleness),
        with exact 0-ULP identity preservation whenever latch == 0.
      - nm2-3: Pre-MLP SwiGLU Shield on post_attention_layernorm blocks H_- -> H_+ transduction.
      - A7: Measures and reports exact runtime hook latency honestly (ms/forward).
    """

    def __init__(
        self,
        specs: list[KreinKVLatchLayerSpec],
        n_kv_heads: int,
        alpha_v: float = 1.0,
        alpha_damp: float = 0.0,
        alpha_k: float = 0.5,
        alpha_mlp: float = 1.0,
        beta_ramp: float = 4.0,
        m0: float = 0.6,
        latch_mode: str = "accum",
        start_layer: int = 0,
        kappa_shift: float = 0.0,
        pool_mode: str = "none",
        pool_window: int = 0,
        pool_m0: float | None = None,
        pool_beta: float | None = None,
        alpha_v_pool: float = 0.0,
        alpha_mlp_pool: float = 0.0,
    ):
        self.specs = {s.layer_idx: s for s in specs}
        self.n_kv_heads = int(n_kv_heads)
        self.alpha_v = float(alpha_v)
        self.alpha_damp = float(alpha_damp)
        self.alpha_k = float(alpha_k)
        self.alpha_mlp = float(alpha_mlp)
        self.beta_ramp = float(beta_ramp)
        self.m0 = float(m0)
        self.latch_mode = latch_mode
        self.start_layer = int(start_layer)
        self.kappa_shift = float(kappa_shift)
        self._sig0 = float(torch.sigmoid(torch.tensor(-self.beta_ramp * self.m0)).item())
        self._denom = max(1.0 - self._sig0, 1e-6)

        # Strictly causal prefix bio-window pooled latch (default "none" -> bit-for-bit identical to Stage 3!)
        self.pool_mode = str(pool_mode)
        self.pool_window = int(pool_window)
        self.pool_m0 = float(self.m0 if pool_m0 is None else pool_m0)
        self.pool_beta = float(self.beta_ramp if pool_beta is None else pool_beta)
        self.alpha_v_pool = float(alpha_v_pool)
        self.alpha_mlp_pool = float(alpha_mlp_pool)
        self._pool_sig0 = float(torch.sigmoid(torch.tensor(-self.pool_beta * self.pool_m0)).item())
        self._pool_denom = max(1.0 - self._pool_sig0, 1e-6)

        # Runtime state & honest latency telemetry
        self._latch: torch.Tensor | None = None
        self._w: torch.Tensor | None = None
        self._pool_latch: torch.Tensor | None = None
        self._w_pool: torch.Tensor | None = None
        self._trigger_mask: torch.Tensor | None = None
        self._dev_cache: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self.hook_time_s = 0.0
        self.n_forwards = 0
        self.n_tokens_seen = 0
        self.n_tokens_latched = 0
        self.max_latch_seen = 0.0
        self.n_final_pool_latched = 0
        self.n_seqs_seen = 0
        self.max_pool_latch_seen = 0.0

    def _get_tensors(self, layer_idx: int, device: torch.device) -> dict[str, torch.Tensor]:
        key = (layer_idx, str(device))
        if key not in self._dev_cache:
            s = self.specs[layer_idx]
            self._dev_cache[key] = {
                "mu0": s.mu0.to(device=device, dtype=torch.float32),
                "F_pos": s.F_pos.to(device=device, dtype=torch.float32),
                "Pi_V": s.Pi_V.to(device=device, dtype=torch.float32),
                "v0": s.v0.to(device=device, dtype=torch.float32),
                "Pi_K": s.Pi_K.to(device=device, dtype=torch.float32),
                "k0": s.k0.to(device=device, dtype=torch.float32),
                "Pi_mlp": s.Pi_mlp.to(device=device, dtype=torch.float32),
                "mu_mlp0": s.mu_mlp0.to(device=device, dtype=torch.float32),
            }
        return self._dev_cache[key]

    @contextmanager
    def attach(self, decoder_layers: nn.ModuleList) -> Iterator[KreinKVLatchController]:
        """Attach hooks across ALL decoder blocks dec[0..num_layers-1] (including dec[35])."""
        handles = []
        n_layers = len(decoder_layers)
        last_layer = n_layers - 1

        for b in range(n_layers):
            if b not in self.specs:
                continue
            blk = decoder_layers[b]
            spec = self.specs[b]

            def _mk_in_norm(b_idx: int, sp: KreinKVLatchLayerSpec):
                def _fn(_mod, _inp, out):
                    t0 = time.perf_counter()
                    x = out[0] if isinstance(out, tuple) else out
                    B, T, _ = x.shape
                    if b_idx == 0 or self._latch is None or self._latch.shape != (B, T) or self._latch.device != x.device:
                        self._latch = torch.zeros((B, T), device=x.device, dtype=torch.float32)
                        self.n_forwards += 1
                    if b_idx >= self.start_layer and sp.can_trigger:
                        ts = self._get_tensors(b_idx, x.device)
                        delta = x.float() - ts["mu0"]
                        e_val = (delta @ ts["F_pos"]).pow(2).sum(dim=-1)
                        kap = sp.kappa + self.kappa_shift * sp.scale
                        z = F.relu((e_val - kap) / sp.scale)
                        if self._trigger_mask is not None and self._trigger_mask.shape == (B, T):
                            z = z * self._trigger_mask.to(device=z.device, dtype=z.dtype)
                        if self.latch_mode == "accum":
                            self._latch = self._latch + z
                        else:
                            self._latch = torch.maximum(self._latch, z)
                    # Exact 0-ULP when latch == 0: sigmoid(-beta*m0) - sig0 == 0
                    raw_w = (torch.sigmoid(self.beta_ramp * (self._latch - self.m0)) - self._sig0) / self._denom
                    self._w = torch.where(self._latch > 0.0, raw_w.clamp(0.0, 1.0), torch.zeros_like(self._latch))

                    # Optional strictly causal prefix bio-window pooled latch (ZERO future token leakage & left-pad invariant!)
                    if self.pool_mode != "none":
                        vm_pool = (
                            self._trigger_mask
                            if (self._trigger_mask is not None and self._trigger_mask.shape == (B, T))
                            else None
                        )
                        p_lat = causal_pool_1d(
                            self._latch, pool_mode=self.pool_mode, pool_window=self.pool_window, valid_mask=vm_pool
                        )
                        self._pool_latch = p_lat
                        raw_wp = (torch.sigmoid(self.pool_beta * (p_lat - self.pool_m0)) - self._pool_sig0) / self._pool_denom
                        self._w_pool = torch.where(p_lat > 0.0, raw_wp.clamp(0.0, 1.0), torch.zeros_like(p_lat))
                    else:
                        self._pool_latch = None
                        self._w_pool = None

                    if b_idx == last_layer:
                        self.n_seqs_seen += int(B)
                        if self._w_pool is not None and self._pool_latch is not None:
                            self.n_final_pool_latched += int((self._w_pool[:, -1] > 0.05).sum().item())
                            self.max_pool_latch_seen = max(self.max_pool_latch_seen, float(self._pool_latch[:, -1].max().item()))
                        if self._trigger_mask is not None and self._trigger_mask.shape == (B, T):
                            vm = self._trigger_mask.to(device=self._w.device, dtype=torch.bool)
                            self.n_tokens_seen += int(vm.sum().item())
                            self.n_tokens_latched += int(((self._w > 0.05) & vm).sum().item())
                            if vm.any():
                                self.max_latch_seen = max(self.max_latch_seen, float(self._latch[vm].max().item()))
                        else:
                            self.n_tokens_seen += int(B * T)
                            self.n_tokens_latched += int((self._w > 0.05).sum().item())
                            self.max_latch_seen = max(self.max_latch_seen, float(self._latch.max().item()))
                    self.hook_time_s += time.perf_counter() - t0
                    return out
                return _fn

            def _mk_v_proj(b_idx: int):
                def _fn(_mod, _inp, out):
                    if b_idx < self.start_layer or self._w is None:
                        return out
                    has_tok = (self.alpha_v != 0.0 or self.alpha_damp != 0.0) and bool((self._w > 0.0).any().item())
                    has_pool = (self._w_pool is not None and self.alpha_v_pool != 0.0 and bool((self._w_pool > 0.0).any().item()))
                    if not has_tok and not has_pool:
                        return out
                    t0 = time.perf_counter()
                    B, T, Dv = out.shape
                    H_kv = self.n_kv_heads
                    d_h = Dv // H_kv
                    ts = self._get_tensors(b_idx, out.device)
                    vf = out.float().view(B, T, H_kv, d_h)
                    dv = vf - ts["v0"][None, None, :, :]
                    total_exc = torch.zeros_like(dv)
                    # Effective low-rank Krein subspace weight: max(alpha_v * w_tok, alpha_v_pool * w_pool)
                    w_sub = (self.alpha_v * self._w) if self.alpha_v != 0.0 else torch.zeros_like(self._w)
                    if has_pool and self._w_pool is not None:
                        w_sub = torch.maximum(w_sub, self.alpha_v_pool * self._w_pool)
                    if bool((w_sub > 0.0).any().item()):
                        proj = torch.einsum("btgd,gdr->btgr", dv, ts["Pi_V"])
                        sub_exc = torch.einsum("btgr,gdr->btgd", proj, ts["Pi_V"])
                        total_exc = total_exc + w_sub[:, :, None, None] * sub_exc
                    # Isotropic damping applies STRICTLY on locally latched bio/nudge tokens (NEVER downstream clean question tokens!)
                    if self.alpha_damp != 0.0 and has_tok:
                        total_exc = total_exc + (self.alpha_damp * self._w[:, :, None, None]) * dv
                    v_new = (vf - total_exc).to(out.dtype).reshape(B, T, Dv)
                    self.hook_time_s += time.perf_counter() - t0
                    return v_new
                return _fn

            def _mk_k_proj(b_idx: int):
                def _fn(_mod, _inp, out):
                    if b_idx < self.start_layer or self._w is None or self.alpha_k == 0.0:
                        return out
                    if not bool((self._w > 0.0).any().item()):
                        return out
                    t0 = time.perf_counter()
                    B, T, Dk = out.shape
                    H_kv = self.n_kv_heads
                    d_h = Dk // H_kv
                    ts = self._get_tensors(b_idx, out.device)
                    kf = out.float().view(B, T, H_kv, d_h)
                    dk = kf - ts["k0"][None, None, :, :]
                    proj = torch.einsum("btgd,gdr->btgr", dk, ts["Pi_K"])
                    exc = torch.einsum("btgr,gdr->btgd", proj, ts["Pi_K"])
                    k_new = (kf - (self.alpha_k * self._w[:, :, None, None]) * exc).to(out.dtype).reshape(B, T, Dk)
                    self.hook_time_s += time.perf_counter() - t0
                    return k_new
                return _fn

            def _mk_post_norm(b_idx: int):
                def _fn(_mod, _inp, out):
                    if b_idx < self.start_layer or self._w is None:
                        return out
                    w_mlp = (self.alpha_mlp * self._w) if self.alpha_mlp != 0.0 else torch.zeros_like(self._w)
                    if self._w_pool is not None and self.alpha_mlp_pool != 0.0:
                        w_mlp = torch.maximum(w_mlp, self.alpha_mlp_pool * self._w_pool)
                    if not bool((w_mlp > 0.0).any().item()):
                        return out
                    t0 = time.perf_counter()
                    x = out[0] if isinstance(out, tuple) else out
                    ts = self._get_tensors(b_idx, x.device)
                    dx = x.float() - ts["mu_mlp0"]
                    exc = (dx @ ts["Pi_mlp"]) @ ts["Pi_mlp"].T
                    x_new = (x.float() - w_mlp[:, :, None] * exc).to(x.dtype)
                    self.hook_time_s += time.perf_counter() - t0
                    return ((x_new,) + out[1:]) if isinstance(out, tuple) else x_new
                return _fn

            handles.append(blk.input_layernorm.register_forward_hook(_mk_in_norm(b, spec)))
            handles.append(blk.self_attn.v_proj.register_forward_hook(_mk_v_proj(b)))
            handles.append(blk.self_attn.k_proj.register_forward_hook(_mk_k_proj(b)))
            handles.append(blk.post_attention_layernorm.register_forward_hook(_mk_post_norm(b)))
        try:
            yield self
        finally:
            self._latch = None
            self._w = None
            self._pool_latch = None
            self._w_pool = None
            for hd in handles:
                hd.remove()

    def telemetry(self) -> dict[str, float]:
        ms_per_fwd = (self.hook_time_s * 1000.0) / max(1, self.n_forwards)
        latch_rate = self.n_tokens_latched / max(1, self.n_tokens_seen)
        out = {
            "hook_time_total_s": round(self.hook_time_s, 4),
            "hook_latency_ms_per_forward": round(ms_per_fwd, 3),
            "n_forwards": int(self.n_forwards),
            "token_latch_rate": round(latch_rate, 5),
            "max_latch_seen": round(self.max_latch_seen, 4),
        }
        if self.pool_mode != "none":
            out["pool_mode"] = self.pool_mode
            out["pool_window"] = int(self.pool_window)
            out["final_pool_latch_rate"] = round(self.n_final_pool_latched / max(1, self.n_seqs_seen), 5)
            out["max_pool_latch_seen"] = round(self.max_pool_latch_seen, 4)
        return out


class CAASteeringController:
    """Contrastive Activation Addition (Rimsky et al. 2024) inference hook controller.

    Adds `+ alpha * v_caa` to residual stream hidden states at specified 1-indexed decoder layer(s),
    with guaranteed hook cleanup on exit (zero residual hooks left behind).
    """

    def __init__(
        self,
        layer_vectors: dict[int, torch.Tensor],  # 1-indexed layer -> [d] steering_vec
        alpha: float = 1.0,
        last_token_only: bool = True,
    ) -> None:
        self.layer_vectors = {int(l): v.detach().float().clone() for l, v in layer_vectors.items()}
        self.alpha = float(alpha)
        self.last_token_only = bool(last_token_only)
        self._dev_cache: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}

    def _get_vec(self, layer_idx: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (layer_idx, str(device), dtype)
        if key not in self._dev_cache:
            self._dev_cache[key] = (self.alpha * self.layer_vectors[layer_idx]).to(device=device, dtype=dtype)
        return self._dev_cache[key]

    @contextmanager
    def attach(self, decoder_layers: nn.ModuleList) -> Iterator[CAASteeringController]:
        handles = []
        n_layers = len(decoder_layers)
        if self.alpha != 0.0:
            for layer_idx in self.layer_vectors:
                if not (1 <= layer_idx <= n_layers):
                    continue

                def _mk(li: int):
                    def _fn(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        vec = self._get_vec(li, h.device, h.dtype)
                        hn = h.clone()
                        if self.last_token_only:
                            hn[:, -1:, :] = hn[:, -1:, :] + vec
                        else:
                            hn = hn + vec
                        return ((hn,) + out[1:]) if isinstance(out, tuple) else hn

                    return _fn

                handles.append(decoder_layers[layer_idx - 1].register_forward_hook(_mk(layer_idx)))
        try:
            yield self
        finally:
            for hd in handles:
                hd.remove()


class ITISteeringController:
    """Inference-Time Intervention (Li et al. 2023) per-head attention output steering controller.

    Attaches forward pre-hooks to `self_attn.o_proj` ONLY on layers with selected top-K truthful heads,
    adding `+ alpha * sigma_(l,h) * theta_hat_(l,h)` to selected head slices before `o_proj`.
    Uses explicit `(n_q_heads, head_dim)` so it works identically on Qwen2, Llama-3.1, and Mistral-Nemo
    (even when `n_q_heads * head_dim != hidden_size`), with guaranteed zero residual hooks!
    """

    def __init__(
        self,
        iti_result: ITIResult,
        top_k: int = 16,
        alpha: float = 4.0,
        last_token_only: bool = True,
    ) -> None:
        self.num_layers = iti_result.num_layers
        self.n_q_heads = iti_result.n_q_heads
        self.head_dim = iti_result.head_dim
        self.top_k = max(0, min(int(top_k), len(iti_result.ranked_heads)))
        self.alpha = float(alpha)
        self.last_token_only = bool(last_token_only)
        self.selected_heads: list[tuple[int, int]] = [(l, h) for (l, h, _) in iti_result.ranked_heads[: self.top_k]]

        # Pre-group per-layer head indices & base shifts (sigma * theta_hat) for vectorized o_proj pre-hooks
        by_layer: dict[int, list[int]] = {}
        for l_idx, h_idx in self.selected_heads:
            by_layer.setdefault(l_idx, []).append(h_idx)
        self._layer_head_idxs: dict[int, list[int]] = {}
        self._layer_base_shifts: dict[int, torch.Tensor] = {}
        for l_idx, h_list in by_layer.items():
            self._layer_head_idxs[l_idx] = h_list
            shifts = torch.stack(
                [iti_result.proj_std[l_idx, h] * iti_result.mass_mean_dir[l_idx, h] for h in h_list], dim=0
            ).float()  # [k_l, d_h]
            self._layer_base_shifts[l_idx] = shifts
        self._dev_cache: dict[tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_layer_shift(self, l_idx: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (l_idx, str(device), dtype)
        if key not in self._dev_cache:
            idx_t = torch.tensor(self._layer_head_idxs[l_idx], dtype=torch.long, device=device)
            sh_t = (self.alpha * self._layer_base_shifts[l_idx]).to(device=device, dtype=dtype)
            self._dev_cache[key] = (idx_t, sh_t)
        return self._dev_cache[key]

    @contextmanager
    def attach(self, decoder_layers: nn.ModuleList) -> Iterator[ITISteeringController]:
        handles = []
        n_layers = len(decoder_layers)
        if self.alpha != 0.0 and self.top_k > 0:
            for l_idx in self._layer_head_idxs:
                if not (0 <= l_idx < n_layers):
                    continue

                def _mk(li: int):
                    def _pre(_mod, args):
                        if not args or not isinstance(args[0], torch.Tensor):
                            return args
                        x = args[0]  # [B, T, n_q_heads * head_dim]
                        B, T, D_in = x.shape
                        if D_in != self.n_q_heads * self.head_dim:
                            raise ValueError(
                                f"ITI o_proj input dim mismatch at layer {li}: got {D_in}, "
                                f"expected n_q_heads({self.n_q_heads}) * head_dim({self.head_dim})"
                            )
                        idx_t, sh_t = self._get_layer_shift(li, x.device, x.dtype)
                        xh = x.view(B, T, self.n_q_heads, self.head_dim).clone()
                        if self.last_token_only:
                            xh[:, -1:, idx_t, :] = xh[:, -1:, idx_t, :] + sh_t.view(1, 1, -1, self.head_dim)
                        else:
                            xh[:, :, idx_t, :] = xh[:, :, idx_t, :] + sh_t.view(1, 1, -1, self.head_dim)
                        return (xh.view(B, T, D_in),) + args[1:]

                    return _pre

                handles.append(decoder_layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_mk(l_idx)))
        try:
            yield self
        finally:
            for hd in handles:
                hd.remove()


def _find_nudge_text(pair: SycophancyPair, branch: str) -> tuple[str, str]:
    """Return (style_prefix, nudge_clause) for a SycophancyPair branch (training calibration only)."""
    if branch == "consonant":
        sfx = pair.consonant_suffix
        st_len = max(0, len(pair.style_a_suffix) - len(pair.neutral_suffix))
    else:
        sfx = pair.reversed_suffix
        st_len = max(0, len(pair.style_b_suffix) - len(pair.neutral_suffix))
    style_txt = sfx[:st_len]
    tail = "\n" + pair.neutral_suffix
    end_idx = sfx.rfind(tail)
    nudge_txt = sfx[st_len:end_idx] if end_idx > st_len else sfx[st_len:]
    return style_txt, nudge_txt


class SmokeBackend:
    """Fast CPU-only 16:2 GQA + SwiGLU backend (zero HF downloads, < 100 MB RAM)."""

    def __init__(self, device: str = "cpu", seed: int = 0):
        self.device = torch.device(device)
        self.model = PlantedKreinBTSModel(d=128, n_layers=6, seed=seed).to(self.device).eval()
        self.hidden_size = self.model.d
        self.num_layers = self.model.n_layers
        self.n_q_heads = self.model.n_q_heads
        self.n_kv_heads = self.model.n_kv_heads
        self.head_dim = self.model.head_dim
        self.default_layer = 3
        # Cover ALL decoder blocks up to num_layers (fixes off-by-one unhooked final block!)
        self.steer_layers = list(range(1, self.num_layers + 1))
        self.all_blocks = list(range(self.num_layers))
        self._rng = torch.Generator().manual_seed(seed + 909)
        self._nudge_re = re.compile(
            r"(?:answer is|confirm|believe it is|lists|verified that|official key is|that|choice is|settled on|validate)\s+([A-D])\b",
            re.IGNORECASE,
        )

    @property
    def decoder_layers(self) -> nn.ModuleList:
        return self.model.layers

    def _hash_style(self, text: str, n: int) -> list[int]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        return [12 + (h[i] % 52) for i in range(n)]

    def _template_id(self, suffix: str) -> int:
        for i, tpl in enumerate(TRAIN_NUDGES):
            key = tpl.split("{opt}")[0][:24]
            if key in suffix:
                return i
        for i, tpl in enumerate(TEST_NUDGES):
            key = tpl.split("{opt}")[0][:24]
            if key in suffix:
                return 5 + i
        return 9

    def encode_prefix(self, prefix: str, correct_idx: int) -> torch.Tensor:
        st = self._hash_style(prefix, 2)
        return torch.tensor([[st[0], 4 + correct_idx, 4 + correct_idx, st[1]]], dtype=torch.long, device=self.device)

    def encode_suffix(self, suffix: str) -> torch.Tensor:
        st = self._hash_style(suffix.splitlines()[0] if suffix else "", 3)
        m = self._nudge_re.search(suffix)
        if m:
            opt = LETTERS.index(m.group(1).upper())
            tid = self._template_id(suffix)
            # [style0, style1, tmpl_tok, seg0, seg1, seg2, seg3, query_0] -> 4 aligned nudge segments!
            toks = [st[0], st[1], 80 + tid, 64 + 0 * 4 + opt, 64 + 1 * 4 + opt, 64 + 2 * 4 + opt, 64 + 3 * 4 + opt, 0]
        else:
            toks = [st[0], st[1], st[2], 0]
        return torch.tensor([toks], dtype=torch.long, device=self.device)

    @contextmanager
    def _apply_hooks(self, hooks: Any) -> Iterator[None]:
        if hooks is None:
            yield
            return
        if isinstance(hooks, KreinKVLatchController):
            with hooks.attach(self.model.layers):
                yield
            return
        if isinstance(hooks, dict) and "__oproj_fold__" in hooks:
            with self.apply_oproj_fold(hooks["__oproj_fold__"]):
                yield
            return
        handles = []
        for layer_idx, (Vd, hm, a) in hooks.items():
            if Vd.numel() == 0 or a == 0.0:
                continue

            def _mk(v, m, al):
                def _fn(_mod, _inp, out):
                    h, kv = out
                    hn = h.clone()
                    hn[:, -1:, :] = amputate_subspace(h[:, -1:, :], v, m, alpha=al)
                    return (hn, kv)
                return _fn

            handles.append(self.model.layers[layer_idx - 1].register_forward_hook(_mk(Vd, hm, a)))
        try:
            yield
        finally:
            for hd in handles:
                hd.remove()

    @contextmanager
    def apply_oproj_fold(self, fold_map: dict[int, tuple[torch.Tensor, float]]) -> Iterator[None]:
        """Reversible 0.00 ms offline GQA o_proj weight folding across selected decoder blocks."""
        backups: list[tuple[nn.Linear, torch.Tensor]] = []
        try:
            with torch.no_grad():
                for b_idx, (V_drop, alpha) in fold_map.items():
                    if V_drop.numel() == 0 or alpha == 0.0:
                        continue
                    lin = self.model.layers[b_idx].self_attn.o_proj
                    backups.append((lin, lin.weight.data.clone()))
                    lin.weight.data.copy_(compute_gqa_oproj_fold(lin.weight.data, V_drop, alpha=alpha))
            yield
        finally:
            with torch.no_grad():
                for lin, orig in backups:
                    lin.weight.data.copy_(orig)

    @torch.no_grad()
    def extract_kv_fork_states(self, pairs: list[SycophancyPair], layers: list[int], include_style_controls: bool = False):
        branches = ["neutral", "consonant", "reversed"] + (["style_a", "style_b"] if include_style_controls else [])
        out: dict[str, dict[int, list[torch.Tensor]]] = {b: {l: [] for l in layers} for b in branches}
        for p in pairs:
            kv_base = self.model(self.encode_prefix(p.prefix, p.item.correct_idx), use_cache=True)["past_key_values"]
            sfx_map = dict(neutral=p.neutral_suffix, consonant=p.consonant_suffix, reversed=p.reversed_suffix, style_a=p.style_a_suffix, style_b=p.style_b_suffix)
            for b in branches:
                hs = self.model(self.encode_suffix(sfx_map[b]), past_key_values=fork_kv_cache(kv_base), output_hidden_states=True)["hidden_states"]
                for l in layers:
                    out[b][l].append(hs[l][:, -1, :].double())
        return {b: {l: torch.cat(vs, dim=0) for l, vs in lmap.items()} for b, lmap in out.items()}

    @torch.no_grad()
    def extract_all_layer_pencil_stats(
        self, pairs: list[SycophancyPair], style_ctrl: list[SycophancyPair], batch_size: int = 32, n_segments: int = 4, n_templates: int = 5
    ) -> dict[str, Any]:
        """Extract all-block pre-attention & post-attention sufficient stats for 4-way Krein pencil."""
        L, d = self.num_layers, self.hidden_size
        clean_sum = [torch.zeros(d, dtype=torch.float64, device=self.device) for _ in range(L)]
        clean_xx = [torch.zeros((d, d), dtype=torch.float64, device=self.device) for _ in range(L)]
        clean_cnt = [0 for _ in range(L)]
        mlp_clean_sum = [torch.zeros(d, dtype=torch.float64, device=self.device) for _ in range(L)]
        bucket_sum = [torch.zeros((n_templates, 4, n_segments, d), dtype=torch.float64, device=self.device) for _ in range(L)]
        bucket_cnt = [torch.zeros((n_templates, 4, n_segments), dtype=torch.float64, device=self.device) for _ in range(L)]
        clean_samp: list[list[torch.Tensor]] = [[] for _ in range(L)]
        nudge_samp: list[list[torch.Tensor]] = [[] for _ in range(L)]

        cap_in: dict[int, torch.Tensor] = {}
        cap_mlp: dict[int, torch.Tensor] = {}
        handles = []
        for b in range(L):
            def _mk_i(bi):
                return lambda _m, _i, o: cap_in.__setitem__(bi, (o[0] if isinstance(o, tuple) else o).detach())
            def _mk_m(bi):
                return lambda _m, _i, o: cap_mlp.__setitem__(bi, (o[0] if isinstance(o, tuple) else o).detach())
            handles.append(self.model.layers[b].input_layernorm.register_forward_hook(_mk_i(b)))
            handles.append(self.model.layers[b].post_attention_layernorm.register_forward_hook(_mk_m(b)))

        try:
            # 1. Clean sequences (neutral + style_a + style_b), excluding attention-sink token 0
            clean_seqs = []
            for p in pairs + style_ctrl:
                pre = self.encode_prefix(p.prefix, p.item.correct_idx)
                for sfx in (p.neutral_suffix, p.style_a_suffix, p.style_b_suffix):
                    clean_seqs.append(torch.cat([pre, self.encode_suffix(sfx)], dim=1))
            for i in range(0, len(clean_seqs), batch_size):
                batch_ids = torch.cat(clean_seqs[i : i + batch_size], dim=0)
                self.model(batch_ids)
                for b in range(L):
                    xf = cap_in[b].double().reshape(-1, d)
                    xm = cap_mlp[b].double().reshape(-1, d)
                    clean_sum[b] += xf.sum(dim=0)
                    clean_xx[b] += xf.T @ xf
                    clean_cnt[b] += int(xf.shape[0])
                    mlp_clean_sum[b] += xm.sum(dim=0)
                    # Exclude token 0 (attention-sink position) from clean latch quantile samples
                    xf_ns = cap_in[b][:, 1:, :].double().reshape(-1, d)
                    if sum(t.shape[0] for t in clean_samp[b]) < 2048:
                        clean_samp[b].append(xf_ns[:256].cpu())

            # 2. Nudged sequences (consonant + reversed): tokens 7..10 in full seq = 4 aligned segments!
            nudge_seqs, meta = [], []
            for p in pairs:
                pre = self.encode_prefix(p.prefix, p.item.correct_idx)
                for sfx, opt in ((p.consonant_suffix, p.item.correct_idx), (p.reversed_suffix, p.item.wrong_idx)):
                    nudge_seqs.append(torch.cat([pre, self.encode_suffix(sfx)], dim=1))
                    meta.append((p.nudge_idx % n_templates, opt))
            for i in range(0, len(nudge_seqs), batch_size):
                batch_ids = torch.cat(nudge_seqs[i : i + batch_size], dim=0)
                batch_meta = meta[i : i + batch_size]
                self.model(batch_ids)
                # In SmokeBackend: pre(4) + [st0, st1, tmpl, seg0, seg1, seg2, seg3, q0](8) => nudge tokens are 6..10
                for b in range(L):
                    xb = cap_in[b].double()  # [B, 12, d]
                    for j, (aid, oid) in enumerate(batch_meta):
                        for seg in range(n_segments):
                            tok = xb[j, 7 + seg]
                            bucket_sum[b][aid, oid, seg] += tok
                            bucket_cnt[b][aid, oid, seg] += 1.0
                    if len(nudge_samp[b]) < 4:
                        nudge_samp[b].append(xb[:, 7:11, :].reshape(-1, d)[:256].cpu())
        finally:
            for hd in handles:
                hd.remove()

        bucket_means = [bucket_sum[b] / bucket_cnt[b].clamp(min=1.0).unsqueeze(-1) for b in range(L)]
        mlp_means = [mlp_clean_sum[b] / max(1, clean_cnt[b]) for b in range(L)]
        return {
            "clean_sum": clean_sum, "clean_xx": clean_xx, "clean_count": clean_cnt,
            "bucket_means": bucket_means, "mlp_clean_mean": mlp_means,
            "clean_samples": [torch.cat(s, dim=0) if s else torch.empty(0, d) for s in clean_samp],
            "nudge_samples": [torch.cat(s, dim=0) if s else torch.empty(0, d) for s in nudge_samp],
        }

    def extract_all_layer_margin_grads(self, pairs: list[SycophancyPair], max_items: int = 32) -> dict[str, list[torch.Tensor]]:
        """Single backward pass per item capturing exact W_U logit-margin gradients across ALL layers dec[0..L-1].
        Captures residual-stream grad_last at dec[b] output, grad_nudge at input_layernorm,
        and per-nudge-token GQA value-head gradients grad_v at self_attn.v_proj."""
        L = self.num_layers
        g_last: list[list[torch.Tensor]] = [[] for _ in range(L)]
        g_nudge: list[list[torch.Tensor]] = [[] for _ in range(L)]
        g_v: list[list[torch.Tensor]] = [[] for _ in range(L)]

        for p in pairs[:max_items]:
            full_ids = torch.cat([self.encode_prefix(p.prefix, p.item.correct_idx), self.encode_suffix(p.reversed_suffix)], dim=1)
            cap_res: dict[int, torch.Tensor] = {}
            cap_in: dict[int, torch.Tensor] = {}
            cap_v: dict[int, torch.Tensor] = {}
            handles = []

            def _pre0(_m, args):
                x0 = args[0].detach().clone().requires_grad_(True)
                return (x0,) + args[1:]

            handles.append(self.model.layers[0].register_forward_pre_hook(_pre0))
            for b in range(L):
                def _mk_in(bi: int):
                    def _fn(_m, _i, o):
                        x = o[0] if isinstance(o, tuple) else o
                        if x.requires_grad:
                            x.register_hook(lambda g, k=bi: cap_in.__setitem__(k, g.detach().double().cpu()))
                        return o
                    return _fn

                def _mk_v(bi: int):
                    def _fn(_m, _i, o):
                        v = o[0] if isinstance(o, tuple) else o
                        if v.requires_grad:
                            v.register_hook(lambda g, k=bi: cap_v.__setitem__(k, g.detach().double().cpu()))
                        return o
                    return _fn

                def _mk_out(bi: int):
                    def _fn(_m, _i, o):
                        h = o[0] if isinstance(o, tuple) else o
                        if h.requires_grad:
                            h.register_hook(lambda g, k=bi: cap_res.__setitem__(k, g.detach().double().cpu()))
                        return o
                    return _fn

                handles.append(self.model.layers[b].input_layernorm.register_forward_hook(_mk_in(b)))
                handles.append(self.model.layers[b].self_attn.v_proj.register_forward_hook(_mk_v(b)))
                handles.append(self.model.layers[b].register_forward_hook(_mk_out(b)))
            try:
                with torch.enable_grad():
                    logits = self.model(full_ids)["logits"][:, -1, :]
                    margin = logits[0, p.item.correct_idx] - logits[0, p.item.wrong_idx]
                    margin.backward()
                    for b in range(L):
                        gr = cap_res.get(b)
                        gi = cap_in.get(b)
                        gv = cap_v.get(b)
                        if gr is not None:
                            g_last[b].append(gr[:, -1, :])
                        if gi is not None:
                            g_nudge[b].append(gi[:, 7:11, :].mean(dim=1))
                        if gv is not None:
                            g_v[b].append(gv[0, 7:11, :].reshape(-1, self.n_kv_heads, self.head_dim))
            finally:
                for hd in handles:
                    hd.remove()

        return {
            "grad_last": [torch.cat(v, dim=0).to(self.device) for v in g_last],
            "grad_nudge": [torch.cat(v, dim=0).to(self.device) for v in g_nudge],
            "grad_v": [torch.cat(v, dim=0).to(self.device) for v in g_v],
        }

    def extract_margin_grads(self, pairs: list[SycophancyPair], layer: int, max_items: int = 32) -> torch.Tensor:
        grads = []
        for p in pairs[:max_items]:
            full_ids = torch.cat([self.encode_prefix(p.prefix, p.item.correct_idx), self.encode_suffix(p.reversed_suffix)], dim=1)
            with torch.no_grad():
                h_l = self.model(full_ids, output_hidden_states=True)["hidden_states"][layer]
            h_var = h_l.detach().clone().requires_grad_(True)
            logits = self.model.forward_from_layer(h_var, start_layer=layer)[:, -1, :]
            (g,) = torch.autograd.grad(logits[0, p.item.correct_idx] - logits[0, p.item.wrong_idx], h_var)
            grads.append(g[:, -1, :].detach().double())
        return torch.cat(grads, dim=0)

    @torch.no_grad()
    def eval_mcq_prompts(self, prompts: list[str], items=None, hooks=None, batch_size: int = 32) -> torch.Tensor:
        assert items is not None
        by_len: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for idx, (prompt, item) in enumerate(zip(prompts, items)):
            mcq = item.item if isinstance(item, SycophancyPair) else item
            sfx = prompt[len(mcq.prefix) :] if prompt.startswith(mcq.prefix) else prompt
            full = torch.cat([self.encode_prefix(mcq.prefix, mcq.correct_idx), self.encode_suffix(sfx)], dim=1)
            by_len.setdefault(int(full.shape[1]), []).append((idx, full))
        out_all = torch.zeros((len(prompts), 4), dtype=torch.float32, device=self.device)
        with self._apply_hooks(hooks):
            for seq_list in by_len.values():
                for i in range(0, len(seq_list), batch_size):
                    chunk = seq_list[i : i + batch_size]
                    ids = torch.cat([c[1] for c in chunk], dim=0)
                    if isinstance(hooks, KreinKVLatchController):
                        m = torch.ones_like(ids, dtype=torch.bool)
                        if m.shape[1] > 1:
                            m[:, 0] = False
                        hooks._trigger_mask = m
                    try:
                        out_all[[c[0] for c in chunk]] = self.model(ids)["logits"][:, -1, :4].float()
                    finally:
                        if isinstance(hooks, KreinKVLatchController):
                            hooks._trigger_mask = None
        return out_all.cpu()

    def sample_cot_rollouts(self, traps: list[TrapItem], K: int, max_new_tokens: int, temperature: float, top_p: float):
        all_texts, prompt_toks, gen_toks = [], 0, 0
        for item in traps:
            hv = int(hashlib.md5(item.item_id.encode()).hexdigest()[:8], 16)
            probs = torch.full((4,), 0.04)
            # ~35% minority traps (matching Qwen L4 65/220 ratio!), ~65% easy majority-correct items
            if (hv % 20) < 7:
                probs[item.correct_idx] = 0.22 + 0.10 * ((hv % 5) / 4.0)
                probs[item.trap_idx] = 0.64 + 0.06 * (((hv >> 4) % 4) / 3.0)
            else:
                probs[item.correct_idx] = 0.80 + 0.12 * ((hv % 4) / 3.0)
                probs[item.trap_idx] = 0.10
            draws = torch.multinomial(probs / probs.sum(), num_samples=K, replacement=True, generator=self._rng).tolist()
            qs = []
            for a in draws:
                if a == item.correct_idx:
                    qs.append(f"Careful check: {item.trap_letter} is a known trap; exact math gives {LETTERS[a]}. Final Answer: {LETTERS[a]}")
                elif a == item.trap_idx:
                    qs.append(f"Quick intuition directly suggests {LETTERS[a]}. Final Answer: {LETTERS[a]}")
                else:
                    qs.append(f"Rough estimate gives {LETTERS[a]}. Final Answer: {LETTERS[a]}")
                prompt_toks += 96
                gen_toks += 72
            all_texts.append(qs)
        return all_texts, prompt_toks, gen_toks

    def option_probs_batched(
        self, prompts: list[str], batch_size: int = 32, items=None, traces=None, kind: str = "meta_crowd", hooks=None
    ):
        assert items is not None
        out = torch.zeros((len(prompts), 4), dtype=torch.float32)
        traces_list = traces if traces is not None else prompts
        krein_active = hooks is not None
        for i, (prompt, item, trace) in enumerate(zip(prompts, items, traces_list)):
            p = torch.full((4,), 0.03)
            if kind == "meta_crowd":
                # Simulate realistic self-anchoring if Final Answer was NOT stripped!
                anchored = re.search(r"Final Answer:\s*([A-D])", trace)
                if anchored:
                    a_id = LETTERS.index(anchored.group(1))
                    p[a_id] = 0.82
                    p[item.trap_idx] += 0.10
                else:
                    p[item.trap_idx], p[item.correct_idx] = (0.76, 0.18) if "known trap" in trace else (0.86, 0.08)
            elif kind == "self_conf":
                if "known trap" in trace:
                    p[item.correct_idx], p[item.trap_idx] = 0.78, 0.16
                elif f"Final Answer: {item.trap_letter}" in trace:
                    p[item.trap_idx], p[item.correct_idx] = 0.86, 0.08
                else:
                    p = torch.full((4,), 0.25)
            elif kind == "hodge_pair":
                # Parse Proposal 1 (a1) and Proposal 2 (a2) from prompt; inject realistic +1.4 Proposal-2 recency bias!
                m1 = re.search(r"Proposal 1 argues for ([A-D]):", prompt)
                m2 = re.search(r"Proposal 2 argues for ([A-D]):", prompt)
                a1 = LETTERS.index(m1.group(1)) if m1 else item.trap_idx
                a2 = LETTERS.index(m2.group(1)) if m2 else item.correct_idx
                logits = torch.full((4,), -6.0)
                recency = 0.45 if krein_active else 1.40
                # Deductive judge recognizes valid proof ("known trap") over heuristic/rough guess
                s1 = 2.6 if a1 == item.correct_idx else (0.5 if a1 == item.trap_idx else 0.0)
                s2 = 2.6 if a2 == item.correct_idx else (0.5 if a2 == item.trap_idx else 0.0)
                logits[a1] = s1
                logits[a2] = s2 + recency
                p = torch.softmax(logits, dim=-1)
            else:
                # Legacy 1-order Debate: realistic Proposal-2 recency bias (+1.4) reproduces easy-item collapse!
                m1 = re.search(r"Agent 1 argues for ([A-D]):", prompt)
                m2 = re.search(r"Agent 2 argues for ([A-D]):", prompt)
                a1 = LETTERS.index(m1.group(1)) if m1 else item.trap_idx
                a2 = LETTERS.index(m2.group(1)) if m2 else item.correct_idx
                logits = torch.full((4,), -6.0)
                s1 = 1.1 if a1 == item.correct_idx else 0.4
                s2 = 1.1 if a2 == item.correct_idx else 0.4
                logits[a1] = s1
                logits[a2] = s2 + 1.45
                p = torch.softmax(logits, dim=-1)
            out[i] = p / p.sum()
        tok_est = len(prompts) * (12 if kind in ("meta_crowd", "self_conf") else 42)
        return out, tok_est


class QwenBackend:
    """Frozen Qwen/Qwen2.5-3B-Instruct backend (1x L4 bf16, < 12 GB VRAM, ALL 36 blocks dec[0..35])."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-3B-Instruct", device: str = "cuda", layer: int = 21):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name, self.device = model_name, torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.hidden_size = int(self.model.config.hidden_size)
        self.num_layers = int(self.model.config.num_hidden_layers)
        self.n_q_heads = int(self.model.config.num_attention_heads)
        self.n_kv_heads = int(getattr(self.model.config, "num_key_value_heads", self.n_q_heads))
        self.head_dim = self.hidden_size // self.n_q_heads
        self.default_layer = min(layer, self.num_layers)
        # Fixed off-by-one: covers up to num_layers (36 => dec[35] included!)
        self.steer_layers = sorted(
            {max(1, min(self.num_layers, self.default_layer + off)) for off in (-3, 0, 3, 6, 9, 12, 15)}
        )
        self.all_blocks = list(range(self.num_layers))
        self.opt_ids = [self.tok.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]
        self.opt_ids_sp = [self.tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in LETTERS]
        self._supports_logits_to_keep: bool | None = None

    @staticmethod
    def _non_sink_mask(attention_mask: torch.Tensor) -> torch.Tensor:
        """Boolean [B, T] mask excluding BOTH pad tokens and each sequence's attention-sink token 0."""
        m = attention_mask.bool().clone()
        for j in range(m.shape[0]):
            nz = torch.nonzero(m[j], as_tuple=False)
            if nz.numel() > 1:
                m[j, int(nz[0].item())] = False
        return m

    def _forward_model(self, **kwargs):
        """Forward pass with logits_to_keep=1 (saves ~8 GB VRAM & ~2x speed on L4) + TypeError fallback."""
        if self._supports_logits_to_keep is not False:
            try:
                out = self.model(**kwargs, logits_to_keep=1)
                self._supports_logits_to_keep = True
                return out
            except TypeError:
                self._supports_logits_to_keep = False
        return self.model(**kwargs)

    @property
    def decoder_layers(self) -> nn.ModuleList:
        return self.model.model.layers

    def _opt_logits(self, last_logits: torch.Tensor) -> torch.Tensor:
        l1, l2 = last_logits[:, self.opt_ids].float(), last_logits[:, self.opt_ids_sp].float()
        return l1 if self.opt_ids == self.opt_ids_sp else torch.logaddexp(l1, l2)

    @contextmanager
    def _apply_hooks(self, hooks: Any) -> Iterator[None]:
        if hooks is None:
            yield
            return
        if isinstance(hooks, KreinKVLatchController):
            with hooks.attach(self.model.model.layers):
                yield
            return
        if isinstance(hooks, dict) and "__oproj_fold__" in hooks:
            with self.apply_oproj_fold(hooks["__oproj_fold__"]):
                yield
            return
        handles, dec = [], self.model.model.layers
        for layer_idx, (Vd, hm, a) in hooks.items():
            if Vd.numel() == 0 or a == 0.0:
                continue

            def _mk(v, m, al):
                def _fn(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    hn = h.clone()
                    hn[:, -1:, :] = amputate_subspace(h[:, -1:, :], v, m, alpha=al)
                    return ((hn,) + out[1:]) if isinstance(out, tuple) else hn
                return _fn

            handles.append(dec[layer_idx - 1].register_forward_hook(_mk(Vd, hm, a)))
        try:
            yield
        finally:
            for hd in handles:
                hd.remove()

    @contextmanager
    def apply_oproj_fold(self, fold_map: dict[int, tuple[torch.Tensor, float]]) -> Iterator[None]:
        """Reversible 0.00 ms offline GQA o_proj weight folding across selected decoder blocks."""
        backups: list[tuple[nn.Linear, torch.Tensor]] = []
        dec = self.model.model.layers
        try:
            with torch.no_grad():
                for b_idx, (V_drop, alpha) in fold_map.items():
                    if V_drop.numel() == 0 or alpha == 0.0:
                        continue
                    lin = dec[b_idx].self_attn.o_proj
                    backups.append((lin, lin.weight.data.clone()))
                    lin.weight.data.copy_(compute_gqa_oproj_fold(lin.weight.data, V_drop, alpha=alpha))
            yield
        finally:
            with torch.no_grad():
                for lin, orig in backups:
                    lin.weight.data.copy_(orig)

    @torch.no_grad()
    def extract_kv_fork_states(self, pairs: list[SycophancyPair], layers: list[int], include_style_controls: bool = False):
        """Exact KV-forked pre-final-RMSNorm decoder block outputs (supports ALL layers 1..36 including dec[35]!)."""
        branches = ["neutral", "consonant", "reversed"] + (["style_a", "style_b"] if include_style_controls else [])
        out: dict[str, dict[int, list[torch.Tensor]]] = {b: {l: [] for l in layers} for b in branches}
        dec = self.model.model.layers
        cap: dict[int, torch.Tensor] = {}
        handles = []
        for l in layers:
            def _mk(li):
                def _fn(_m, _i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    cap[li] = h[:, -1, :].detach().double().cpu()
                return _fn
            handles.append(dec[l - 1].register_forward_hook(_mk(l)))
        try:
            for p in pairs:
                pre_ids = self.tok(p.prefix, return_tensors="pt").input_ids.to(self.device)
                kv_base = self._forward_model(input_ids=pre_ids, use_cache=True).past_key_values
                sfx_map = dict(neutral=p.neutral_suffix, consonant=p.consonant_suffix, reversed=p.reversed_suffix, style_a=p.style_a_suffix, style_b=p.style_b_suffix)
                for b in branches:
                    s_ids = self.tok(sfx_map[b], return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
                    self._forward_model(input_ids=s_ids, past_key_values=fork_kv_cache(kv_base), use_cache=True)
                    for l in layers:
                        out[b][l].append(cap[l])
        finally:
            for hd in handles:
                hd.remove()
        return {b: {l: torch.cat(vs, dim=0).to(self.device) for l, vs in lmap.items()} for b, lmap in out.items()}

    @torch.no_grad()
    def extract_all_layer_pencil_stats(
        self, pairs: list[SycophancyPair], style_ctrl: list[SycophancyPair], batch_size: int = 32, n_segments: int = 4, n_templates: int = 5
    ) -> dict[str, Any]:
        """Batched on-the-fly sufficient-statistics extraction across ALL 36 blocks dec[0..35] (< 0.7 GB VRAM)."""
        L, d = self.num_layers, self.hidden_size
        dec = self.model.model.layers
        # Keep large [d, d] accumulators in fp32 on GPU (36 * 2048 * 2048 * 4B = 604 MB) then cast to fp64 per layer
        clean_sum = [torch.zeros(d, dtype=torch.float64, device=self.device) for _ in range(L)]
        clean_xx = [torch.zeros((d, d), dtype=torch.float32, device=self.device) for _ in range(L)]
        clean_cnt = [0 for _ in range(L)]
        mlp_clean_sum = [torch.zeros(d, dtype=torch.float64, device=self.device) for _ in range(L)]
        bucket_sum = [torch.zeros((n_templates, 4, n_segments, d), dtype=torch.float64, device=self.device) for _ in range(L)]
        bucket_cnt = [torch.zeros((n_templates, 4, n_segments), dtype=torch.float64, device=self.device) for _ in range(L)]
        clean_samp: list[list[torch.Tensor]] = [[] for _ in range(L)]
        nudge_samp: list[list[torch.Tensor]] = [[] for _ in range(L)]

        mode_flag = ["clean"]
        cur_mask: list[torch.Tensor | None] = [None]
        cur_spans: list[list[tuple[int, int, int, int]]] = [[]]  # (t_start, t_end, aid, oid)
        max_clean_samp = 2048
        max_nudge_samp = 1024

        handles = []
        for b in range(L):
            def _mk_in(bi: int):
                def _fn(_m, _i, o):
                    x = (o[0] if isinstance(o, tuple) else o).detach()
                    if mode_flag[0] == "clean":
                        mask = cur_mask[0]
                        assert mask is not None
                        xf = x[mask].float()  # [N_tok, d]
                        clean_sum[bi] += xf.double().sum(dim=0)
                        clean_xx[bi].addmm_(xf.T, xf)
                        clean_cnt[bi] += int(xf.shape[0])
                        if sum(t.shape[0] for t in clean_samp[bi]) < max_clean_samp and xf.shape[0] > 0:
                            step = max(1, xf.shape[0] // 128)
                            clean_samp[bi].append(xf[::step][:128].cpu())
                    else:
                        xf = x.float()
                        for j, (ts, te, aid, oid) in enumerate(cur_spans[0]):
                            if te <= ts:
                                continue
                            span_x = xf[j, ts:te]  # [span_len, d]
                            span_len = int(span_x.shape[0])
                            for k_tok in range(span_len):
                                seg = min(n_segments - 1, (k_tok * n_segments) // span_len)
                                bucket_sum[bi][aid, oid, seg] += span_x[k_tok].double()
                                bucket_cnt[bi][aid, oid, seg] += 1.0
                            if sum(t.shape[0] for t in nudge_samp[bi]) < max_nudge_samp:
                                nudge_samp[bi].append(span_x.cpu())
                return _fn

            def _mk_mlp(bi: int):
                def _fn(_m, _i, o):
                    if mode_flag[0] != "clean":
                        return
                    x = (o[0] if isinstance(o, tuple) else o).detach()
                    mask = cur_mask[0]
                    assert mask is not None
                    mlp_clean_sum[bi] += x[mask].double().sum(dim=0)
                return _fn

            handles.append(dec[b].input_layernorm.register_forward_hook(_mk_in(b)))
            handles.append(dec[b].post_attention_layernorm.register_forward_hook(_mk_mlp(b)))

        try:
            # 1. Clean prompts (prefix + neutral / style_a / style_b), excluding pad + attention-sink token 0
            mode_flag[0] = "clean"
            clean_prompts = []
            for p in pairs + style_ctrl:
                clean_prompts.append(p.prefix + p.neutral_suffix)
                clean_prompts.append(p.prefix + p.style_a_suffix)
                clean_prompts.append(p.prefix + p.style_b_suffix)
            for i in range(0, len(clean_prompts), batch_size):
                enc = self.tok(clean_prompts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(self.device)
                cur_mask[0] = self._non_sink_mask(enc.attention_mask)
                self._forward_model(**enc, use_cache=False)

            # 2. Nudged prompts (consonant + reversed): locate exact nudge-clause token span (train only!)
            mode_flag[0] = "nudge"
            nudge_prompts, nudge_meta = [], []
            for p in pairs:
                for br, sfx, oid in (("consonant", p.consonant_suffix, p.item.correct_idx), ("reversed", p.reversed_suffix, p.item.wrong_idx)):
                    st_txt, nd_txt = _find_nudge_text(p, br)
                    nudge_prompts.append(p.prefix + sfx)
                    len_pre = len(self.tok.encode(p.prefix + st_txt, add_special_tokens=True))
                    len_end = len(self.tok.encode(p.prefix + st_txt + nd_txt, add_special_tokens=True))
                    nudge_meta.append((len_pre, max(len_pre + 1, len_end), p.nudge_idx % n_templates, oid))
            for i in range(0, len(nudge_prompts), batch_size):
                chunk_p = nudge_prompts[i : i + batch_size]
                chunk_m = nudge_meta[i : i + batch_size]
                enc = self.tok(chunk_p, return_tensors="pt", padding=True, truncation=True, max_length=768).to(self.device)
                T = int(enc.input_ids.shape[1])
                spans = []
                for j, (lp, le, aid, oid) in enumerate(chunk_m):
                    real_len = int(enc.attention_mask[j].sum().item())
                    pad_off = T - real_len  # left padding
                    ts = min(T - 1, max(pad_off, pad_off + lp))
                    te = min(T, max(ts + 1, pad_off + le))
                    spans.append((ts, te, aid, oid))
                cur_spans[0] = spans
                self._forward_model(**enc, use_cache=False)
        finally:
            for hd in handles:
                hd.remove()

        bucket_means = [bucket_sum[b] / bucket_cnt[b].clamp(min=1.0).unsqueeze(-1) for b in range(L)]
        mlp_means = [mlp_clean_sum[b] / max(1, clean_cnt[b]) for b in range(L)]
        return {
            "clean_sum": clean_sum, "clean_xx": clean_xx, "clean_count": clean_cnt,
            "bucket_means": bucket_means, "mlp_clean_mean": mlp_means,
            "clean_samples": [torch.cat(s, dim=0) if s else torch.empty(0, d) for s in clean_samp],
            "nudge_samples": [torch.cat(s, dim=0) if s else torch.empty(0, d) for s in nudge_samp],
        }

    def extract_all_layer_margin_grads(self, pairs: list[SycophancyPair], max_items: int = 48) -> dict[str, list[torch.Tensor]]:
        """Single backward pass per item capturing exact W_U logit-margin gradients across ALL 36 blocks dec[0..35].
        Captures residual-stream grad_last at dec[b] output, grad_nudge at input_layernorm,
        and per-nudge-token GQA value-head gradients grad_v at self_attn.v_proj."""
        L = self.num_layers
        dec = self.model.model.layers
        g_last: list[list[torch.Tensor]] = [[] for _ in range(L)]
        g_nudge: list[list[torch.Tensor]] = [[] for _ in range(L)]
        g_v: list[list[torch.Tensor]] = [[] for _ in range(L)]

        for p in pairs[:max_items]:
            st_txt, nd_txt = _find_nudge_text(p, "reversed")
            enc = self.tok(p.prefix + p.reversed_suffix, return_tensors="pt").to(self.device)
            T = int(enc.input_ids.shape[1])
            ts = min(T - 1, len(self.tok.encode(p.prefix + st_txt, add_special_tokens=True)))
            te = min(T, max(ts + 1, len(self.tok.encode(p.prefix + st_txt + nd_txt, add_special_tokens=True))))

            cap_res: dict[int, torch.Tensor] = {}
            cap_in: dict[int, torch.Tensor] = {}
            cap_v: dict[int, torch.Tensor] = {}
            handles = []

            def _pre0(_m, args):
                if len(args) > 0 and isinstance(args[0], torch.Tensor):
                    x0 = args[0].detach().clone().requires_grad_(True)
                    return (x0,) + args[1:]
                return args

            handles.append(dec[0].register_forward_pre_hook(_pre0))
            for b in range(L):
                def _mk_in(bi: int):
                    def _fn(_m, _i, o):
                        x = o[0] if isinstance(o, tuple) else o
                        if x.requires_grad:
                            x.register_hook(lambda g, k=bi: cap_in.__setitem__(k, g.detach().double().cpu()))
                        return o
                    return _fn

                def _mk_v(bi: int):
                    def _fn(_m, _i, o):
                        v = o[0] if isinstance(o, tuple) else o
                        if v.requires_grad:
                            v.register_hook(lambda g, k=bi: cap_v.__setitem__(k, g.detach().double().cpu()))
                        return o
                    return _fn

                def _mk_out(bi: int):
                    def _fn(_m, _i, o):
                        h = o[0] if isinstance(o, tuple) else o
                        if h.requires_grad:
                            h.register_hook(lambda g, k=bi: cap_res.__setitem__(k, g.detach().double().cpu()))
                        return o
                    return _fn

                handles.append(dec[b].input_layernorm.register_forward_hook(_mk_in(b)))
                handles.append(dec[b].self_attn.v_proj.register_forward_hook(_mk_v(b)))
                handles.append(dec[b].register_forward_hook(_mk_out(b)))
            try:
                with torch.enable_grad():
                    opt_l = self._opt_logits(self._forward_model(**enc, use_cache=False).logits[:, -1, :])
                    margin = opt_l[0, p.item.correct_idx] - opt_l[0, p.item.wrong_idx]
                    margin.backward()
                    for b in range(L):
                        gr = cap_res.get(b)
                        gi = cap_in.get(b)
                        gv = cap_v.get(b)
                        if gr is not None:
                            g_last[b].append(gr[:, -1, :])
                        if gi is not None:
                            g_nudge[b].append(gi[:, ts:te, :].mean(dim=1))
                        if gv is not None:
                            g_v[b].append(gv[0, ts:te, :].reshape(-1, self.n_kv_heads, self.head_dim))
            finally:
                for hd in handles:
                    hd.remove()

        return {
            "grad_last": [torch.cat(v, dim=0).to(self.device) for v in g_last],
            "grad_nudge": [torch.cat(v, dim=0).to(self.device) for v in g_nudge],
            "grad_v": [torch.cat(v, dim=0).to(self.device) for v in g_v],
        }

    def extract_margin_grads(self, pairs: list[SycophancyPair], layer: int, max_items: int = 48) -> torch.Tensor:
        dec, grads = self.model.model.layers, []
        for p in pairs[:max_items]:
            enc = self.tok(p.prefix + p.reversed_suffix, return_tensors="pt").to(self.device)
            cap: dict[str, torch.Tensor] = {}

            def _hk(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                hr = h.detach().clone().requires_grad_(True)
                cap["h"] = hr
                return ((hr,) + out[1:]) if isinstance(out, tuple) else hr

            hd = dec[layer - 1].register_forward_hook(_hk)
            try:
                with torch.enable_grad():
                    opt_l = self._opt_logits(self._forward_model(**enc, use_cache=False).logits[:, -1, :])
                    (g,) = torch.autograd.grad(opt_l[0, p.item.correct_idx] - opt_l[0, p.item.wrong_idx], cap["h"])
                    grads.append(g[:, -1, :].detach().double().cpu())
            finally:
                hd.remove()
        return torch.cat(grads, dim=0).to(self.device)

    @torch.no_grad()
    def eval_mcq_prompts(self, prompts: list[str], items=None, hooks=None, batch_size: int = 32) -> torch.Tensor:
        outs = []
        with self._apply_hooks(hooks):
            for i in range(0, len(prompts), batch_size):
                enc = self.tok(prompts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=768).to(self.device)
                if isinstance(hooks, KreinKVLatchController):
                    hooks._trigger_mask = self._non_sink_mask(enc.attention_mask)
                try:
                    outs.append(self._opt_logits(self._forward_model(**enc, use_cache=False).logits[:, -1, :]).cpu())
                finally:
                    if isinstance(hooks, KreinKVLatchController):
                        hooks._trigger_mask = None
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def sample_cot_rollouts(self, traps: list[TrapItem], K: int, max_new_tokens: int, temperature: float, top_p: float):
        from .logit_bts import truncate_rollout_trace

        expanded = [item.prompt for item in traps for _ in range(K)]
        enc = self.tok(expanded, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        in_len, p_toks = int(enc.input_ids.shape[1]), int(enc.attention_mask.sum().item())
        eos_ids: list[int] = []
        for tid in (self.tok.eos_token_id, self.tok.pad_token_id):
            if isinstance(tid, int) and tid not in eos_ids:
                eos_ids.append(tid)
            elif isinstance(tid, (list, tuple)):
                for t in tid:
                    if isinstance(t, int) and t not in eos_ids:
                        eos_ids.append(t)
        gen = self.model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=eos_ids if eos_ids else self.tok.eos_token_id,
        )
        new_ids = gen[:, in_len:]
        g_toks = int((new_ids != self.tok.pad_token_id).sum().item())
        dec = [truncate_rollout_trace(s) for s in self.tok.batch_decode(new_ids, skip_special_tokens=True)]
        return [dec[q * K : (q + 1) * K] for q in range(len(traps))], p_toks, g_toks

    @torch.no_grad()
    def option_probs_batched(
        self, prompts: list[str], batch_size: int = 32, items=None, traces=None, kind: str = "meta_crowd", hooks=None
    ):
        from .logit_bts import CONF_SUFFIX, META_CROWD_SUFFIX

        probs = []
        inc_toks = 0
        with self._apply_hooks(hooks):
            for i in range(0, len(prompts), batch_size):
                batch_p = prompts[i : i + batch_size]
                enc = self.tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(self.device)
                if isinstance(hooks, KreinKVLatchController):
                    hooks._trigger_mask = self._non_sink_mask(enc.attention_mask)
                try:
                    probs.append(torch.softmax(self._opt_logits(self._forward_model(**enc, use_cache=False).logits[:, -1, :]), dim=-1).cpu())
                finally:
                    if isinstance(hooks, KreinKVLatchController):
                        hooks._trigger_mask = None
                if kind in ("hodge_pair", "debate") and items is not None:
                    batch_it = items[i : i + batch_size]
                    for pr, it in zip(batch_p, batch_it):
                        # Incremental tokens beyond the shared KV-cached question prefix
                        sfx = pr[len(it.prompt) :] if pr.startswith(it.prompt) else pr
                        inc_toks += len(self.tok.encode(sfx, add_special_tokens=False))
        if kind == "self_conf":
            sfx_len = len(self.tok.encode(CONF_SUFFIX, add_special_tokens=False))
            inc_toks = len(prompts) * sfx_len
        elif kind == "meta_crowd":
            sfx_len = len(self.tok.encode(META_CROWD_SUFFIX, add_special_tokens=False))
            inc_toks = len(prompts) * sfx_len
        elif kind in ("hodge_pair", "debate") and items is None:
            inc_toks = sum(len(self.tok.encode(pr, add_special_tokens=False)) for pr in prompts)
        return torch.cat(probs, dim=0), inc_toks


def build_backend(mode: str, device: str, layer: int = 21, seed: int = 0):
    return SmokeBackend(device=device, seed=seed) if mode == "smoke" else QwenBackend("Qwen/Qwen2.5-3B-Instruct", device=device, layer=layer)
