"""Mini MeowGPT: Delay-Pattern Autoregressive Neural Audio Transformer for Cat Vocalizations.

Inspired by AudioLM / MusicGen / DolphinGemma:
- Operates over K=4 EnCodec 24kHz RVQ codebooks (75 Hz frame rate, vocab 1024 per codebook).
- Uses MusicGen-style delay pattern across codebooks so fine codebooks attend to coarse
  codebooks at the same frame.
- Supports Classifier-Free Guidance (CFG) for expressive emotion/context conditioning.
- Supports both single-turn generation ([EMO] -> meow -> [EOS]) and two-turn
  call-and-response continuation ([EMO_A] -> meow_A -> [SEP] -> [EMO_B] -> meow_B -> [EOS]).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


CODEBOOK_SIZE = 1024
PAD_ID = 1024
BOS_ID = 1025
EOS_ID = 1026
SEP_ID = 1027
UNCOND_ID = 1028
EMO_OFFSET = 1029
INTENT_OFFSET = 1041


@dataclass
class MeowGPTConfig:
    n_codebooks: int = 4
    num_emotions: int = 12
    num_intents: int = 0
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff: int = 1024
    max_seq_len: int = 640
    dropout: float = 0.1

    @property
    def vocab_size(self) -> int:
        if self.num_intents > 0:
            return max(EMO_OFFSET + self.num_emotions, INTENT_OFFSET + self.num_intents)
        return EMO_OFFSET + self.num_emotions

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MeowGPTConfig":
        d = dict(d)
        d.setdefault("num_intents", 0)
        return cls(**d)


def build_delayed_block(
    codes: torch.Tensor,
    cond_token: int,
    end_token: int = EOS_ID,
    pad_token: int = PAD_ID,
) -> torch.Tensor:
    """Convert raw RVQ codes [K, T] into a delayed block [K, 1 + T + K].

    Layout for K=4, T=3:
        idx 0: [cond, cond, cond, cond]
        idx 1: [a0_0, PAD,  PAD,  PAD ]
        idx 2: [a0_1, a1_0, PAD,  PAD ]
        idx 3: [a0_2, a1_1, a2_0, PAD ]
        idx 4: [END,  a1_2, a2_1, a3_0]
        idx 5: [PAD,  END,  a2_2, a3_1]
        idx 6: [PAD,  PAD,  END,  a3_2]
        idx 7: [PAD,  PAD,  PAD,  END ]
    """
    K, T = codes.shape
    L = 1 + T + K
    out = torch.full((K, L), pad_token, dtype=torch.long, device=codes.device)
    out[:, 0] = cond_token
    for k in range(K):
        if T > 0:
            out[k, 1 + k : 1 + k + T] = codes[k]
        out[k, 1 + k + T] = end_token
    return out


def undelay_block(delayed_audio: torch.Tensor) -> torch.Tensor:
    """Extract raw RVQ codes [K, T] from delayed audio steps (excluding leading cond token).

    delayed_audio has shape [K, T + K], where codebook k contains T frames at indices [k : k + T].
    """
    K, L = delayed_audio.shape
    T = max(0, L - K)
    if T == 0:
        return torch.zeros((K, 0), dtype=torch.long, device=delayed_audio.device)
    out = torch.zeros((K, T), dtype=torch.long, device=delayed_audio.device)
    for k in range(K):
        out[k] = delayed_audio[k, k : k + T].clamp(0, CODEBOOK_SIZE - 1)
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: MeowGPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(out))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: MeowGPTConfig):
        super().__init__()
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1, h2 = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(h1) * h2))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MeowGPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniMeowGPT(nn.Module):
    def __init__(self, cfg: MeowGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = nn.ModuleList([
            nn.Embedding(cfg.vocab_size, cfg.d_model) for _ in range(cfg.n_codebooks)
        ])
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.heads = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.vocab_size, bias=False) for _ in range(cfg.n_codebooks)
        ])

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, K, T] integer token sequence
        Returns:
            logits: [B, K, T, V]
        """
        B, K, T = x.shape
        assert K == self.cfg.n_codebooks
        h = sum(self.embeddings[k](x[:, k, :]) for k in range(K)) / math.sqrt(K)
        h = self.emb_drop(h)

        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        for blk in self.blocks:
            h = blk(h, cos, sin)
        h = self.norm_f(h)

        logits = torch.stack([self.heads[k](h) for k in range(K)], dim=1)  # [B, K, T, V]
        return logits

    def compute_loss(
        self,
        seq: torch.Tensor,
        loss_mask: Optional[torch.Tensor] = None,
        codebook_weights: tuple[float, ...] = (1.6, 1.1, 0.85, 0.7),
        label_smoothing: float = 0.03,
    ) -> tuple[torch.Tensor, list[float]]:
        """Next-token cross entropy across K codebooks, weighted toward coarse codebooks."""
        inp = seq[:, :, :-1]
        tgt = seq[:, :, 1:]
        logits = self.forward(inp)  # [B, K, T-1, V]
        B, K, Tm1, V = logits.shape

        total_loss = torch.tensor(0.0, device=seq.device)
        weight_sum = 0.0
        per_cb_losses = []
        for k in range(K):
            w = codebook_weights[k] if k < len(codebook_weights) else 1.0
            t_k = tgt[:, k, :].clone()
            if loss_mask is not None:
                t_k = t_k.masked_fill(~loss_mask[:, 1:], PAD_ID)
            # Ignore PAD_ID
            loss_k = F.cross_entropy(
                logits[:, k, :, :].reshape(-1, V),
                t_k.reshape(-1),
                ignore_index=PAD_ID,
                label_smoothing=label_smoothing,
            )
            if not torch.isnan(loss_k):
                total_loss = total_loss + w * loss_k
                weight_sum += w
                per_cb_losses.append(float(loss_k.item()))
            else:
                per_cb_losses.append(0.0)

        return total_loss / max(weight_sum, 1e-6), per_cb_losses

    @torch.no_grad()
    def generate(
        self,
        cond_token: int,
        prompt_codes: Optional[torch.Tensor] = None,
        prompt_cond_token: Optional[int] = None,
        max_frames: int = 180,
        min_frames: int = 24,
        temperature: float = 0.9,
        top_p: float = 0.92,
        top_k: int = 80,
        cfg_scale: float = 2.0,
        repetition_penalty: float = 1.08,
        seed: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively generate RVQ cat meow codes [K, T_gen].

        Returns:
            gen_codes: [K, T_gen] decoded audio codes (values in 0..1023)
            full_seq: [K, L_total] full token sequence (for visualization)
        """
        self.eval()
        device = next(self.parameters()).device
        K = self.cfg.n_codebooks

        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
        else:
            gen = None

        use_cfg = cfg_scale > 1.0 and cond_token != UNCOND_ID

        # Build initial prefix sequence
        if prompt_codes is not None and prompt_codes.shape[1] > 0:
            p_cond = prompt_cond_token if prompt_cond_token is not None else UNCOND_ID
            # Reserve space so prompt + reply fits inside max_seq_len
            max_prompt_frames = max(30, self.cfg.max_seq_len - max_frames - 2 * K - 8)
            p_codes = prompt_codes[:, -max_prompt_frames:].to(device)
            prompt_block_cond = build_delayed_block(p_codes, p_cond, end_token=SEP_ID)
            reply_start_cond = torch.full((K, 1), cond_token, dtype=torch.long, device=device)
            seq_cond = torch.cat([prompt_block_cond, reply_start_cond], dim=1)

            if use_cfg:
                prompt_block_uncond = build_delayed_block(p_codes, UNCOND_ID, end_token=SEP_ID)
                reply_start_uncond = torch.full((K, 1), UNCOND_ID, dtype=torch.long, device=device)
                seq_uncond = torch.cat([prompt_block_uncond, reply_start_uncond], dim=1)
        else:
            seq_cond = torch.full((K, 1), cond_token, dtype=torch.long, device=device)
            if use_cfg:
                seq_uncond = torch.full((K, 1), UNCOND_ID, dtype=torch.long, device=device)

        reply_start_idx = seq_cond.shape[1]  # index where reply audio begins
        max_steps = min(max_frames + K, self.cfg.max_seq_len - reply_start_idx - 1)
        eos_step: Optional[int] = None

        # Track consecutive identical-token runs on CB0 to prevent attractor freeze
        # while allowing natural 40-80ms sustained meow harmonics.
        max_consec_cb0 = 4

        for step in range(max_steps):
            if use_cfg:
                batch_inp = torch.stack([seq_cond, seq_uncond], dim=0)  # [2, K, L]
                logits_both = self.forward(batch_inp)[:, :, -1, :]  # [2, K, V]
                # Stronger CFG on coarse semantic codebooks (CB0/CB1), gentler on fine timbre (CB2/CB3)
                logits = torch.empty_like(logits_both[0])
                for k in range(K):
                    eff_cfg = cfg_scale if k == 0 else (1.0 + (cfg_scale - 1.0) * (0.65 ** k))
                    logits[k] = logits_both[1, k] + eff_cfg * (logits_both[0, k] - logits_both[1, k])
            else:
                logits = self.forward(seq_cond.unsqueeze(0))[0, :, -1, :]  # [K, V]

            next_tokens = torch.full((K,), PAD_ID, dtype=torch.long, device=device)

            for k in range(K):
                # Enforce delay pattern structure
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

                # Mask disallowed tokens
                mask = torch.ones_like(l_k, dtype=torch.bool)
                mask[:CODEBOOK_SIZE] = False
                if k == 0 and step >= min_frames:
                    mask[EOS_ID] = False
                l_k = l_k.masked_fill(mask, float("-inf"))

                # Consecutive-run anti-stall guard on CB0 (and gentle on CB1)
                if k <= 1 and step > k:
                    hist = seq_cond[k, reply_start_idx + k :]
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
                                penalty_strength = 0.65 if k == 0 else 0.35
                                l_k[last_tok] -= penalty_strength * (run_len - max_consec_cb0 + 1)

                # Optional mild frequency penalty if caller explicitly sets repetition_penalty > 1.0
                if repetition_penalty > 1.0 and k == 0 and step > 12:
                    recent = seq_cond[0, max(reply_start_idx, seq_cond.shape[1] - 24):]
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

                # Top-P (nucleus)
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

            # Force EOS if we hit max_frames before codebook 0 terminated
            if eos_step is None and step == max_steps - K:
                eos_step = step
                next_tokens[0] = EOS_ID

            seq_cond = torch.cat([seq_cond, next_tokens.unsqueeze(1)], dim=1)
            if use_cfg:
                seq_uncond = torch.cat([seq_uncond, next_tokens.unsqueeze(1)], dim=1)

            if eos_step is not None and step >= eos_step + K - 1:
                break

        reply_delayed = seq_cond[:, reply_start_idx:]
        gen_codes = undelay_block(reply_delayed)
        return gen_codes, seq_cond
