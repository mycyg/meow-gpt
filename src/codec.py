"""Wrapper around Meta's pretrained EnCodec 24kHz neural audio codec."""

from __future__ import annotations

import numpy as np
import torch
from transformers import EncodecModel

from .audio_utils import TARGET_SR, denoise_cat_audio, normalize_audio


class MeowCodec:
    """Encodes/decodes 24kHz mono feline audio into K=4 RVQ discrete tokens + 128-d latents."""

    def __init__(
        self,
        model_id: str = "facebook/encodec_24khz",
        bandwidth: float = 3.0,  # 3.0 kbps => 4 codebooks @ 75 Hz
        device: str = "cpu",
    ):
        self.model_id = model_id
        self.bandwidth = bandwidth
        self.device = torch.device(device)
        self.model = EncodecModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.sample_rate = int(self.model.config.sampling_rate)
        assert self.sample_rate == TARGET_SR, f"Expected {TARGET_SR}Hz, got {self.sample_rate}"
        self.n_codebooks = self.model.quantizer.get_num_quantizers_for_bandwidth(bandwidth)

    @torch.no_grad()
    def encode(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode 1D float32 waveform (24kHz) into discrete RVQ codes and continuous latents.

        Returns:
            codes: [K, T] int16 array (values 0..1023)
            latent: [128, T] float32 array (EnCodec encoder hidden states)
        """
        if len(wav) < 320:
            wav = np.pad(wav, (0, 320 - len(wav)))

        x = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
        # Encoder forward: [1, 128, T]
        emb = self.model.encoder(x)
        # RVQ encode: [K, 1, T]
        codes = self.model.quantizer.encode(emb, bandwidth=self.bandwidth)
        codes_np = codes[:, 0, :].cpu().numpy().astype(np.int16)
        latent_np = emb[0].cpu().numpy().astype(np.float32)
        return codes_np, latent_np

    @torch.no_grad()
    def decode(self, codes: np.ndarray | torch.Tensor, denoise: bool = True, is_hiss: bool = False) -> np.ndarray:
        """Decode discrete RVQ codes [K, T] back into crisp 24kHz float32 mono waveform."""
        if isinstance(codes, np.ndarray):
            c = torch.from_numpy(codes.astype(np.int64))
        else:
            c = codes.detach().cpu().long()

        if c.ndim == 2:
            # Expect [K, T] -> quantizer.decode expects [K, B, T]
            c = c.unsqueeze(1)
        elif c.ndim == 3 and c.shape[0] == 1:
            # [1, K, T] -> [K, 1, T]
            c = c.transpose(0, 1)

        if c.shape[-1] == 0:
            return np.zeros(TARGET_SR // 2, dtype=np.float32)

        c = c.clamp(0, 1023).to(self.device)
        emb = self.model.quantizer.decode(c)  # [1, 128, T]
        wav = self.model.decoder(emb)[0, 0].cpu().numpy().astype(np.float32)
        if denoise:
            if is_hiss:
                return denoise_cat_audio(wav, TARGET_SR, strength=0.25, gate_db=-30.0)
            return denoise_cat_audio(wav, TARGET_SR, strength=0.90, gate_db=-32.0)
        return normalize_audio(wav, target_peak=0.90)
