"""True Multimodal Meow-to-Text LLM (NatureLM-audio / Qwen-Audio style):

EnCodec 128-d latents + 16-d acoustic profile
  -> AudioToQwenProjector (strided Conv1D 6x compression -> 12.5 Hz audio tokens in 896-d Qwen space)
  -> Qwen2.5-0.5B-Instruct with lightweight toggleable native PyTorch LoRA
  -> Free-form Chinese / English feline translation & behavioral reasoning!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Toggleable low-rank adapter wrapping an existing nn.Linear (no external peft dependency)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.enabled = True
        self.drop = nn.Dropout(dropout)
        # Keep LoRA params in fp32 for stable Apple Silicon MPS optimization
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        x_f = self.drop(x.float())
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_lora(
    model: nn.Module,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> list[LoRALinear]:
    """Replace target Linear layers inside Qwen with LoRALinear adapters."""
    for p in model.parameters():
        p.requires_grad_(False)

    adapters: list[LoRALinear] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                lora = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                setattr(module, child_name, lora)
                adapters.append(lora)
    return adapters


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if ".lora_A" in k or ".lora_B" in k
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    own = model.state_dict()
    for k, v in state.items():
        if k in own:
            own[k].copy_(v.to(own[k].device, dtype=own[k].dtype))


@dataclass
class AudioProjectorConfig:
    encodec_dim: int = 128
    acoustic_dim: int = 24  # 16 acoustic features + 8 grounded mood-anchor probabilities
    llm_dim: int = 1024
    hidden_dim: int = 384
    lora_r: int = 16
    lora_alpha: float = 32.0
    num_moods: int = 8

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AudioProjectorConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class AudioToQwenProjector(nn.Module):
    """Compresses 75Hz EnCodec latents [B, 128, T] + grounded acoustic/mood anchor [B, 24] into Qwen 1024-d embeddings."""

    def __init__(self, cfg: AudioProjectorConfig):
        super().__init__()
        self.cfg = cfg
        self.in_norm = nn.LayerNorm(cfg.encodec_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(cfg.encodec_dim, cfg.hidden_dim, kernel_size=5, stride=3, padding=2),
            nn.GroupNorm(8, cfg.hidden_dim),
            nn.GELU(),
            nn.Conv1d(cfg.hidden_dim, cfg.hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, cfg.hidden_dim),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.llm_dim),
            nn.LayerNorm(cfg.llm_dim),
            nn.GELU(),
            nn.Linear(cfg.llm_dim, cfg.llm_dim),
        )
        self.acoustic_tok = nn.Sequential(
            nn.Linear(cfg.acoustic_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.llm_dim),
        )
        # Auxiliary alignment head forces projected audio embeddings to preserve sharp feline mood separation
        self.aux_mood_head = nn.Linear(cfg.hidden_dim + cfg.acoustic_dim, cfg.num_moods)
        self.audio_start = nn.Parameter(torch.randn(1, 1, cfg.llm_dim) * 0.02)
        self.audio_end = nn.Parameter(torch.randn(1, 1, cfg.llm_dim) * 0.02)

    def forward(
        self,
        latent: torch.Tensor,
        acoustic_vec: torch.Tensor,
        return_aux: bool = False,
    ):
        B = latent.shape[0]
        x = self.in_norm(latent.float().transpose(1, 2)).transpose(1, 2)
        conv_h = self.conv(x)                     # [B, hidden_dim, T']
        toks = self.proj(conv_h.transpose(1, 2))  # [B, T', llm_dim]
        ac_f = acoustic_vec.float()
        ac_t = self.acoustic_tok(ac_f).unsqueeze(1)
        start = self.audio_start.expand(B, -1, -1)
        end = self.audio_end.expand(B, -1, -1)
        out = torch.cat([start, ac_t, toks, end], dim=1)
        if return_aux:
            pooled = conv_h.mean(dim=-1)
            aux_logits = self.aux_mood_head(torch.cat([pooled, ac_f], dim=-1))
            return out, aux_logits
        return out
