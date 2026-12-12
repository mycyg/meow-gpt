"""Cross-Modal Text-to-MeowGPT: Qwen2.5 Multilingual Hidden States -> Perceiver Bridge -> Mini MeowGPT.

Maps arbitrary Chinese/English/multilingual text representations from Qwen2.5-0.5B-Instruct
into P=8 continuous conditioning prefix tokens that drive our pretrained Delay-Pattern Mini MeowGPT
with Classifier-Free Guidance (CFG) and consecutive-run anti-stall sampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_meowgpt import (
    BOS_ID,
    CODEBOOK_SIZE,
    EOS_ID,
    MeowGPTConfig,
    MiniMeowGPT,
    PAD_ID,
    RMSNorm,
    build_delayed_block,
    precompute_rope,
    undelay_block,
)


@dataclass
class Text2MeowConfig:
    text_dim: int = 1024          # Qwen3-0.6B hidden size
    num_prefix_tokens: int = 8    # P continuous cross-modal prefix tokens
    bridge_heads: int = 6
    bridge_layers: int = 2
    meowgpt_cfg: dict = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Text2MeowConfig":
        return cls(**d)


class CrossAttentionResamplerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = RMSNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        kv: torch.Tensor,
        kv_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.norm_q(queries)
        k = v = self.norm_kv(kv)
        out, _ = self.attn(q, k, v, key_padding_mask=kv_key_padding_mask, need_weights=False)
        queries = queries + out
        queries = queries + self.ff(self.norm_ff(queries))
        return queries


class QwenTextBridge(nn.Module):
    """Perceiver-style cross-modal bridge: [B, L_text, 896] -> [B, P=8, d_meow]."""

    def __init__(self, text_dim: int, d_meow: int, num_prefix: int = 8, n_heads: int = 6, n_layers: int = 2):
        super().__init__()
        self.num_prefix = num_prefix
        self.in_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, d_meow),
            nn.GELU(),
            nn.Linear(d_meow, d_meow),
        )
        self.queries = nn.Parameter(torch.randn(1, num_prefix, d_meow) * 0.02)
        self.blocks = nn.ModuleList([
            CrossAttentionResamplerBlock(d_meow, n_heads, dropout=0.1) for _ in range(n_layers)
        ])
        self.out_norm = RMSNorm(d_meow)
        # Learned null prefix for Classifier-Free Guidance (CFG)
        self.uncond_prefix = nn.Parameter(torch.randn(1, num_prefix, d_meow) * 0.02)

    def forward(
        self,
        text_hidden: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            text_hidden: [B, L, text_dim]
            text_mask: [B, L] True for valid text tokens
            drop_mask: [B] True where sample should use uncond_prefix (CFG dropout)
        Returns:
            prefix: [B, P, d_meow]
        """
        B = text_hidden.shape[0]
        kv = self.in_proj(text_hidden)
        key_pad = (~text_mask) if text_mask is not None else None
        q = self.queries.expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, kv, kv_key_padding_mask=key_pad)
        prefix = self.out_norm(q)

        if drop_mask is not None and drop_mask.any():
            null_p = self.out_norm(self.uncond_prefix).expand(B, -1, -1)
            prefix = torch.where(drop_mask.view(B, 1, 1), null_p, prefix)
        return prefix

    def get_uncond(self, batch_size: int) -> torch.Tensor:
        return self.out_norm(self.uncond_prefix).expand(batch_size, -1, -1)


class Text2MeowGPT(nn.Module):
    """Unified Text-Conditioned Autoregressive Cat Audio Generator."""

    def __init__(self, cfg: Text2MeowConfig):
        super().__init__()
        self.cfg = cfg
        gpt_cfg = MeowGPTConfig.from_dict(cfg.meowgpt_cfg)
        # Ensure max_seq_len fits P prefix tokens + delayed audio
        if gpt_cfg.max_seq_len < 520:
            gpt_cfg.max_seq_len = 520
        self.gpt = MiniMeowGPT(gpt_cfg)
        self.bridge = QwenTextBridge(
            text_dim=cfg.text_dim,
            d_meow=gpt_cfg.d_model,
            num_prefix=cfg.num_prefix_tokens,
            n_heads=cfg.bridge_heads,
            n_layers=cfg.bridge_layers,
        )
        # Recompute RoPE table with safe length
        cos, sin = precompute_rope(gpt_cfg.d_model // gpt_cfg.n_heads, gpt_cfg.max_seq_len + cfg.num_prefix_tokens + 16)
        self.gpt.register_buffer("rope_cos", cos, persistent=False)
        self.gpt.register_buffer("rope_sin", sin, persistent=False)

    def load_pretrained_meowgpt(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        missing, unexpected = self.gpt.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"Warm-started Text2MeowGPT from {ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})")

    def forward_with_prefix(self, prefix_emb: torch.Tensor, audio_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prefix_emb: [B, P, D] continuous text prefix embeddings
            audio_tokens: [B, K, T] integer token sequence starting with BOS_ID
        Returns:
            logits_audio: [B, K, T, V] logits aligned with audio_tokens positions
        """
        B, K, T = audio_tokens.shape
        P = prefix_emb.shape[1]
        audio_emb = sum(self.gpt.embeddings[k](audio_tokens[:, k, :]) for k in range(K)) / math.sqrt(K)
        audio_emb = self.gpt.emb_drop(audio_emb)

        h = torch.cat([prefix_emb, audio_emb], dim=1)  # [B, P + T, D]
        L = h.shape[1]
        cos = self.gpt.rope_cos[:L]
        sin = self.gpt.rope_sin[:L]
        for blk in self.gpt.blocks:
            h = blk(h, cos, sin)
        h = self.gpt.norm_f(h)

        # Slice out the audio positions [P : P + T]
        h_aud = h[:, P:, :]
        logits = torch.stack([self.gpt.heads[k](h_aud) for k in range(K)], dim=1)  # [B, K, T, V]
        return logits

    def compute_loss(
        self,
        text_hidden: torch.Tensor,
        text_mask: torch.Tensor,
        audio_seq: torch.Tensor,
        cfg_drop_prob: float = 0.15,
        codebook_weights: tuple[float, ...] = (1.6, 1.1, 0.85, 0.7),
        label_smoothing: float = 0.03,
    ) -> tuple[torch.Tensor, list[float]]:
        B = audio_seq.shape[0]
        drop_mask = (torch.rand(B, device=audio_seq.device) < cfg_drop_prob) if self.training else None
        prefix = self.bridge(text_hidden, text_mask, drop_mask=drop_mask)

        inp = audio_seq[:, :, :-1]
        tgt = audio_seq[:, :, 1:]
        logits = self.forward_with_prefix(prefix, inp)  # [B, K, Tm1, V]
        _, K, _, V = logits.shape

        total_loss = torch.tensor(0.0, device=audio_seq.device)
        w_sum = 0.0
        per_cb = []
        for k in range(K):
            w = codebook_weights[k] if k < len(codebook_weights) else 1.0
            loss_k = F.cross_entropy(
                logits[:, k, :, :].reshape(-1, V),
                tgt[:, k, :].reshape(-1),
                ignore_index=PAD_ID,
                label_smoothing=label_smoothing,
            )
            if not torch.isnan(loss_k):
                total_loss = total_loss + w * loss_k
                w_sum += w
                per_cb.append(float(loss_k.item()))
            else:
                per_cb.append(0.0)
        return total_loss / max(w_sum, 1e-6), per_cb

    @torch.no_grad()
    def generate_from_text_hidden(
        self,
        text_hidden: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        max_frames: int = 165,
        min_frames: int = 32,
        temperature: float = 0.92,
        top_p: float = 0.93,
        top_k: int = 140,
        cfg_scale: float = 2.4,
        repetition_penalty: float = 1.08,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressively generate RVQ cat codes [K, T_gen] conditioned on Qwen hidden states."""
        self.eval()
        device = next(self.parameters()).device
        K = self.gpt.cfg.n_codebooks

        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
        else:
            gen = None

        text_hidden = text_hidden.to(device).float()
        if text_mask is not None:
            text_mask = text_mask.to(device).bool()

        prefix_cond = self.bridge(text_hidden, text_mask)  # [1, P, D]
        use_cfg = cfg_scale > 1.0
        if use_cfg:
            prefix_uncond = self.bridge.get_uncond(1)
            prefix_both = torch.cat([prefix_cond, prefix_uncond], dim=0)  # [2, P, D]

        seq = torch.full((K, 1), BOS_ID, dtype=torch.long, device=device)
        max_steps = min(max_frames + K, 480)
        eos_step: Optional[int] = None
        max_consec_cb0 = 4

        for step in range(max_steps):
            if use_cfg:
                inp_both = seq.unsqueeze(0).expand(2, -1, -1)
                logits_both = self.forward_with_prefix(prefix_both, inp_both)[:, :, -1, :]  # [2, K, V]
                logits = torch.empty_like(logits_both[0])
                for k in range(K):
                    eff_cfg = cfg_scale if k == 0 else (1.0 + (cfg_scale - 1.0) * (0.65 ** k))
                    logits[k] = logits_both[1, k] + eff_cfg * (logits_both[0, k] - logits_both[1, k])
            else:
                logits = self.forward_with_prefix(prefix_cond, seq.unsqueeze(0))[0, :, -1, :]

            next_tokens = torch.full((K,), PAD_ID, dtype=torch.long, device=device)

            for k in range(K):
                if step < k:
                    next_tokens[k] = PAD_ID
                    continue
                if eos_step is not None:
                    if step == eos_step + k:
                        next_tokens[k] = EOS_ID
                        continue
                    elif step > eos_step + k:
                        next_tokens[k] = PAD_ID
                        continue

                l_k = logits[k].clone()
                mask = torch.ones_like(l_k, dtype=torch.bool)
                mask[:CODEBOOK_SIZE] = False
                if k == 0 and step >= min_frames:
                    mask[EOS_ID] = False
                l_k = l_k.masked_fill(mask, float("-inf"))

                # Consecutive-run anti-stall guard on CB0 / CB1
                if k <= 1 and step > k:
                    hist = seq[k, 1 + k :]
                    if hist.numel() >= max_consec_cb0:
                        last_tok = int(hist[-1].item())
                        if 0 <= last_tok < CODEBOOK_SIZE:
                            run_len = 0
                            for val in reversed(hist.tolist()):
                                if val == last_tok:
                                    run_len += 1
                                else:
                                    break
                            if run_len >= max_consec_cb0:
                                l_k[last_tok] -= (0.65 if k == 0 else 0.35) * (run_len - max_consec_cb0 + 1)

                if repetition_penalty > 1.0 and k == 0 and step > 12:
                    recent = seq[0, max(1, seq.shape[1] - 24) :]
                    valid_recent = recent[(recent >= 0) & (recent < CODEBOOK_SIZE)]
                    if valid_recent.numel() > 0:
                        counts = torch.bincount(valid_recent, minlength=CODEBOOK_SIZE)
                        over = torch.where(counts >= 6)[0]
                        if over.numel() > 0:
                            l_k[over] -= (repetition_penalty - 1.0) * (counts[over].float() - 5.0) * 1.5

                # Crisp studio stratified sampling: expressive CB0, progressively tighter CB1->CB3 to eliminate codec hiss
                cb_temp_mult = (1.0, 0.78, 0.56, 0.44)
                cb_topk_caps = (max(48, min(top_k, 80)), 40, 18, 10)
                cb_topp_caps = (top_p, min(top_p, 0.84), min(top_p, 0.70), min(top_p, 0.58))

                eff_temp = max(temperature * cb_temp_mult[min(k, 3)], 1e-4)
                l_k = l_k / eff_temp

                if top_k > 0:
                    eff_topk = min(cb_topk_caps[min(k, 3)], CODEBOOK_SIZE + 1)
                    v_topk, _ = torch.topk(l_k, eff_topk)
                    l_k = l_k.masked_fill(l_k < v_topk[-1], float("-inf"))

                probs = F.softmax(l_k, dim=-1)
                eff_topp = cb_topp_caps[min(k, 3)]
                if 0.0 < eff_topp < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    remove = cum_probs > eff_topp
                    remove[1:] = remove[:-1].clone()
                    remove[0] = False
                    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-8)
                    sampled_pos = torch.multinomial(sorted_probs, 1, generator=gen)
                    tok = sorted_idx[sampled_pos].item()
                else:
                    tok = torch.multinomial(probs, 1, generator=gen).item()

                next_tokens[k] = tok
                if k == 0 and tok == EOS_ID:
                    eos_step = step

            if eos_step is None and step == max_steps - K:
                eos_step = step
                next_tokens[0] = EOS_ID

            seq = torch.cat([seq, next_tokens.unsqueeze(1)], dim=1)
            if eos_step is not None and step >= eos_step + K - 1:
                break

        return undelay_block(seq[:, 1:])
