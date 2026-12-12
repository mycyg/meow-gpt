"""Cat Emotion & Fine-Grained Original-Meaning Semantic Decoder (v4).

Operates on EnCodec 128-d latents + 16-d acoustic prosody features.
Provides:
  - CatMoodClassifier (v1-v3 backwards-compatible 8-mood classifier)
  - CatSemanticDecoder (v4 multi-head decoder: 8 moods + 32 fine-grained communicative
    intents + 1024-d continuous vector aligned to Qwen3-Embedding-0.6B space).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ClassifierConfig:
    encodec_dim: int = 128
    acoustic_dim: int = 16
    hidden_dim: int = 192
    num_classes: int = 8
    dropout: float = 0.25

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ClassifierConfig":
        return cls(**d)


@dataclass
class SemanticDecoderConfig:
    encodec_dim: int = 128
    acoustic_dim: int = 16
    hidden_dim: int = 224
    num_moods: int = 8
    num_intents: int = 32
    sem_dim: int = 1024
    dropout: float = 0.25

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SemanticDecoderConfig":
        return cls(**d)


class MultiScaleConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.2):
        super().__init__()
        c_mid = out_ch // 3
        c_rem = out_ch - 2 * c_mid
        self.b3 = nn.Conv1d(in_ch, c_mid, kernel_size=3, padding=1)
        self.b5 = nn.Conv1d(in_ch, c_mid, kernel_size=5, padding=2)
        self.b7 = nn.Conv1d(in_ch, c_rem, kernel_size=7, padding=3)
        self.norm = nn.GroupNorm(8, out_ch)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b3(x), self.b5(x), self.b7(x)], dim=1)
        h = F.gelu(self.norm(h))
        h = self.drop(h)
        return h + self.skip(x)


class AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(dim, dim // 2, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(dim // 2, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn(x)  # [B, C, T]
        scores = scores.masked_fill(~mask.unsqueeze(1), -1e4)
        w = F.softmax(scores, dim=-1)
        mean = torch.sum(w * x, dim=-1)
        var = torch.sum(w * (x - mean.unsqueeze(-1)).pow(2), dim=-1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return torch.cat([mean, std], dim=-1)


class CatMoodClassifier(nn.Module):
    def __init__(self, cfg: ClassifierConfig):
        super().__init__()
        self.cfg = cfg
        self.in_norm = nn.LayerNorm(cfg.encodec_dim)
        self.conv1 = MultiScaleConvBlock(cfg.encodec_dim, cfg.hidden_dim, cfg.dropout)
        self.conv2 = MultiScaleConvBlock(cfg.hidden_dim, cfg.hidden_dim, cfg.dropout)
        self.pool = AttentiveStatsPool(cfg.hidden_dim)

        self.acoustic_mlp = nn.Sequential(
            nn.Linear(cfg.acoustic_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(cfg.dropout * 0.5),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        self.head = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2 + 64, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.num_classes),
        )

    def forward(
        self,
        latent: torch.Tensor,
        mask: torch.Tensor,
        acoustic_vec: torch.Tensor,
    ) -> torch.Tensor:
        x = self.in_norm(latent.transpose(1, 2)).transpose(1, 2)
        x = x * mask.unsqueeze(1).float()
        x = self.conv1(x)
        x = x * mask.unsqueeze(1).float()
        x = self.conv2(x)
        pooled = self.pool(x, mask)
        ac = self.acoustic_mlp(acoustic_vec)
        return self.head(torch.cat([pooled, ac], dim=-1))


class CatSemanticDecoder(nn.Module):
    """v4 Multi-Task Cat Acoustic-to-Original-Meaning Decoder.

    Outputs:
      - mood_logits:   [B, 8]    Parent feline emotion family
      - intent_logits: [B, 32]   Fine-grained communicative original meaning
      - sem_embed:     [B, 1024] L2-normalized continuous semantic vector in Qwen3-Embedding space
    """

    def __init__(self, cfg: SemanticDecoderConfig):
        super().__init__()
        self.cfg = cfg
        self.in_norm = nn.LayerNorm(cfg.encodec_dim)
        self.conv1 = MultiScaleConvBlock(cfg.encodec_dim, cfg.hidden_dim, cfg.dropout)
        self.conv2 = MultiScaleConvBlock(cfg.hidden_dim, cfg.hidden_dim, cfg.dropout)
        self.pool = AttentiveStatsPool(cfg.hidden_dim)

        self.acoustic_mlp = nn.Sequential(
            nn.Linear(cfg.acoustic_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(cfg.dropout * 0.4),
            nn.Linear(96, 96),
            nn.GELU(),
        )

        fused_dim = cfg.hidden_dim * 2 + 96
        self.shared = nn.Sequential(
            nn.Linear(fused_dim, 320),
            nn.LayerNorm(320),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.mood_head = nn.Linear(320, cfg.num_moods)
        self.intent_head = nn.Sequential(
            nn.Linear(320 + 96, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(cfg.dropout * 0.6),
            nn.Linear(256, cfg.num_intents),
        )
        self.sem_head = nn.Sequential(
            nn.Linear(320 + 96, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, cfg.sem_dim),
        )

    def forward(
        self,
        latent: torch.Tensor,
        mask: torch.Tensor,
        acoustic_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.in_norm(latent.transpose(1, 2)).transpose(1, 2)
        x = x * mask.unsqueeze(1).float()
        x = self.conv1(x)
        x = x * mask.unsqueeze(1).float()
        x = self.conv2(x)
        pooled = self.pool(x, mask)
        ac = self.acoustic_mlp(acoustic_vec)
        h = self.shared(torch.cat([pooled, ac], dim=-1))
        mood_logits = self.mood_head(h)
        h_fine = torch.cat([h, ac], dim=-1)
        intent_logits = self.intent_head(h_fine)
        # Hierarchically reinforce parent mood consistency into fine-grained intent logits
        mood_expand = mood_logits.repeat_interleave(4, dim=-1)
        intent_logits = intent_logits + 0.45 * mood_expand
        sem_embed = F.normalize(self.sem_head(h_fine), p=2, dim=-1)
        return mood_logits, intent_logits, sem_embed
