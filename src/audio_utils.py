"""Audio loading, preprocessing, pitch/acoustic profiling, and spectrogram utilities.

Zero ffmpeg dependency: operates directly via soundfile + scipy + numpy + torch.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
from scipy import signal


TARGET_SR = 24000


def load_audio_mono(
    source: Union[str, Path, bytes],
    target_sr: int = TARGET_SR,
) -> tuple[np.ndarray, int]:
    """Load WAV/FLAC/OGG audio from path or raw bytes into float32 mono at target_sr."""
    if isinstance(source, (bytes, bytearray)):
        buf = io.BytesIO(source)
        wav, sr = sf.read(buf, dtype="float32", always_2d=False)
    else:
        wav, sr = sf.read(str(source), dtype="float32", always_2d=False)

    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if sr != target_sr and len(wav) > 0:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        wav = signal.resample_poly(wav, up, down).astype(np.float32)

    return wav, target_sr


def trim_silence(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    top_db: float = 32.0,
    pad_ms: float = 60.0,
    min_duration_s: float = 0.25,
) -> np.ndarray:
    """Trim leading and trailing silence while preserving natural attack/release."""
    if len(wav) < int(sr * min_duration_s):
        return wav

    frame_len = int(sr * 0.02)
    hop = int(sr * 0.01)
    if len(wav) <= frame_len:
        return wav

    n_frames = 1 + (len(wav) - frame_len) // hop
    rms = np.array([
        np.sqrt(np.mean(wav[i * hop : i * hop + frame_len] ** 2) + 1e-12)
        for i in range(n_frames)
    ])
    peak = rms.max()
    if peak < 1e-5:
        return wav

    thresh = peak * (10.0 ** (-top_db / 20.0))
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return wav

    pad_samples = int(sr * pad_ms / 1000.0)
    start = max(0, active[0] * hop - pad_samples)
    end = min(len(wav), active[-1] * hop + frame_len + pad_samples)
    trimmed = wav[start:end]
    if len(trimmed) < int(sr * min_duration_s):
        return wav
    return trimmed


def estimate_snr_db(wav: np.ndarray, sr: int = TARGET_SR) -> float:
    """Estimate clip signal-to-noise ratio (dB) from 95th vs 15th percentile frame RMS."""
    frame = int(sr * 0.03)
    hop = int(sr * 0.015)
    if len(wav) < frame * 4:
        return 0.0
    n = 1 + (len(wav) - frame) // hop
    rms = np.array([
        np.sqrt(np.mean(wav[i * hop : i * hop + frame] ** 2) + 1e-12)
        for i in range(n)
    ])
    sig = float(np.percentile(rms, 95))
    noise = float(np.percentile(rms, 15))
    return float(20.0 * np.log10((sig + 1e-8) / (noise + 1e-8)))


def denoise_cat_audio(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    strength: float = 1.0,
    gate_db: float = -34.0,
) -> np.ndarray:
    """Studio cleanup for feline vocalizations: bandpass (55Hz-7.8kHz) + Wiener spectral denoise + soft silence gate.

    Strips out room hiss, low-frequency rumble, and EnCodec high-frequency quantization fuzz
    while preserving purrs (down to ~55Hz), expressive meow harmonics, and crisp chirps.
    """
    if len(wav) < 512:
        return normalize_audio(wav)

    x = wav.astype(np.float32) - float(np.mean(wav))

    # 1. Zero-phase bandpass: remove sub-55Hz mic rumble & >7.8kHz harsh codec fizz
    sos = signal.butter(4, [55.0, min(7800.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    x = signal.sosfiltfilt(sos, x).astype(np.float32)

    # 2. Gentle Wiener-style spectral subtraction using quietest 20% frames as noise floor
    nperseg = 512
    noverlap = 384
    _, _, Zxx = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    if mag.shape[1] >= 8:
        frame_energy = np.mean(mag ** 2, axis=0)
        q_idx = np.argsort(frame_energy)[: max(2, int(mag.shape[1] * 0.22))]
        noise_psd = np.median(mag[:, q_idx] ** 2, axis=1, keepdims=True)
        # Slightly stronger attenuation above 3.5kHz where EnCodec hiss concentrates
        freqs = np.fft.rfftfreq(nperseg, d=1.0 / sr)[:, None]
        hf_boost = np.where(freqs > 3500.0, 1.35, 1.0).astype(np.float32)
        sig_psd = mag ** 2
        # Over-subtracted Wiener gain with smooth floor (avoids musical noise)
        gain = np.maximum(0.06, 1.0 - (strength * 1.15 * hf_boost * noise_psd) / (sig_psd + 1e-10))
        # Smooth gain over time & frequency to prevent metallic ringing
        gain = signal.convolve2d(gain, np.ones((3, 3), dtype=np.float32) / 9.0, mode="same", boundary="symm")
        Z_clean = (mag * gain) * np.exp(1j * phase)
        _, x = signal.istft(Z_clean, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
        x = x[: len(wav)].astype(np.float32)

    # 3. Soft RMS envelope gate to silence dead air between multi-meow phrases cleanly
    frame = int(sr * 0.025)
    hop = int(sr * 0.010)
    if len(x) > frame * 2:
        n_f = 1 + (len(x) - frame) // hop
        f_rms = np.array([
            np.sqrt(np.mean(x[i * hop : i * hop + frame] ** 2) + 1e-12)
            for i in range(n_f)
        ], dtype=np.float32)
        peak_rms = float(np.percentile(f_rms, 98))
        if peak_rms > 1e-5:
            thresh = peak_rms * float(10.0 ** (gate_db / 20.0))
            # Smooth sigmoid-like gate (0.04 floor in silence, 1.0 in active meow)
            ratio = f_rms / max(thresh, 1e-8)
            env_f = np.clip((ratio - 0.55) / 1.15, 0.0, 1.0)
            env_f = 0.03 + 0.97 * (env_f ** 1.5)
            # Smooth envelope over ~60ms so meow attack/release stays silky natural
            k_smooth = np.hanning(7).astype(np.float32)
            k_smooth /= k_smooth.sum()
            env_f = np.convolve(env_f, k_smooth, mode="same")
            t_f = np.linspace(0.0, 1.0, len(env_f), dtype=np.float32)
            t_s = np.linspace(0.0, 1.0, len(x), dtype=np.float32)
            env_s = np.interp(t_s, t_f, env_f).astype(np.float32)
            x = x * env_s

    return normalize_audio(x, target_peak=0.90)


def normalize_audio(wav: np.ndarray, target_peak: float = 0.90) -> np.ndarray:
    """Peak-normalize audio gently and remove DC offset."""
    if len(wav) == 0:
        return wav
    wav = wav - float(np.mean(wav))
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-5:
        wav = wav * (target_peak / peak)
    # Short 8ms fade in/out to avoid clicks
    fade = min(int(TARGET_SR * 0.008), len(wav) // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wav = wav.copy()
        wav[:fade] *= ramp
        wav[-fade:] *= ramp[::-1]
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def wav_to_bytes(wav: np.ndarray, sr: int = TARGET_SR) -> bytes:
    """Encode float32 mono waveform into 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def augment_waveform(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    semitones: float = 0.0,
    gain_db: float = 0.0,
    noise_std: float = 0.0,
) -> np.ndarray:
    """Lightweight pitch/speed shift & gain augmentation suitable for cat vocalizations."""
    out = wav.copy()
    if abs(semitones) > 1e-3:
        # Pitch+speed micro-shift (cat vocal tract scaling)
        factor = 2.0 ** (semitones / 12.0)
        new_len = max(int(sr * 0.2), int(round(len(out) / factor)))
        x_old = np.linspace(0.0, 1.0, len(out), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        out = np.interp(x_new, x_old, out).astype(np.float32)
    if abs(gain_db) > 1e-3:
        out = out * float(10.0 ** (gain_db / 20.0))
    if noise_std > 0.0:
        out = out + np.random.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return normalize_audio(out, target_peak=0.88)


def estimate_f0_contour(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    fmin: float = 120.0,
    fmax: float = 1800.0,
) -> np.ndarray:
    """Estimate feline fundamental frequency contour (Hz) using normalized autocorrelation."""
    frame_len = int(sr * 0.04)  # 40ms
    hop = int(sr * 0.015)       # 15ms
    if len(wav) < frame_len:
        return np.array([], dtype=np.float32)

    min_lag = max(1, int(sr / fmax))
    max_lag = min(frame_len - 2, int(sr / fmin))
    if min_lag >= max_lag:
        return np.array([], dtype=np.float32)

    n_frames = 1 + (len(wav) - frame_len) // hop
    win = np.hanning(frame_len).astype(np.float32)
    f0s = []
    global_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))

    for i in range(n_frames):
        seg = wav[i * hop : i * hop + frame_len]
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        if rms < global_rms * 0.25:
            continue
        seg = (seg - seg.mean()) * win
        # FFT autocorrelation
        nfft = 1 << (2 * frame_len - 1).bit_length()
        spec = np.fft.rfft(seg, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:frame_len]
        if ac[0] <= 1e-9:
            continue
        ac = ac / ac[0]
        region = ac[min_lag:max_lag]
        idx = int(np.argmax(region))
        peak_val = float(region[idx])
        if peak_val > 0.38:
            lag = min_lag + idx
            f0s.append(sr / lag)

    return np.array(f0s, dtype=np.float32)


def extract_acoustic_profile(wav: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Compute a 16-dim acoustic feature vector plus human-readable vocal profile."""
    duration = float(len(wav) / sr)
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(wav).astype(np.float32)))))

    # Short-time spectrum
    nperseg = min(1024, max(64, len(wav)))
    freqs, _, Zxx = signal.stft(wav, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.abs(Zxx) + 1e-8
    power = mag ** 2

    # Spectral centroid, rolloff, flatness, bandwidth
    mag_sum = np.sum(mag, axis=0) + 1e-8
    centroid = float(np.mean(np.sum(freqs[:, None] * mag, axis=0) / mag_sum))
    bw = float(np.mean(np.sqrt(np.sum(((freqs[:, None] - centroid) ** 2) * mag, axis=0) / mag_sum)))
    cum_p = np.cumsum(power, axis=0)
    total_p = cum_p[-1:, :] + 1e-8
    rolloff_idx = np.argmax(cum_p >= 0.85 * total_p, axis=0)
    rolloff = float(np.mean(freqs[rolloff_idx]))
    flatness = float(np.mean(np.exp(np.mean(np.log(mag), axis=0)) / np.mean(mag, axis=0)))

    # Band energy ratios (low purr/growl <300Hz, core meow 300-1800Hz, high hiss/harmonic >1800Hz)
    p_total = float(np.sum(power)) + 1e-8
    low_ratio = float(np.sum(power[freqs < 300.0]) / p_total)
    mid_ratio = float(np.sum(power[(freqs >= 300.0) & (freqs < 1800.0)]) / p_total)
    high_ratio = float(np.sum(power[freqs >= 1800.0]) / p_total)

    # Energy envelope dynamics
    frame_rms = np.sqrt(np.mean(power, axis=0))
    rms_std = float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-8))

    # Pitch contour stats
    f0s = estimate_f0_contour(wav, sr)
    if len(f0s) >= 2:
        f0_mean = float(np.mean(f0s))
        f0_std = float(np.std(f0s))
        f0_max = float(np.max(f0s))
        # Normalized slope from first third to last third
        n3 = max(1, len(f0s) // 3)
        f0_slope = float((np.mean(f0s[-n3:]) - np.mean(f0s[:n3])) / (f0_mean + 1e-6))
    elif len(f0s) == 1:
        f0_mean = float(f0s[0])
        f0_std = 0.0
        f0_max = float(f0s[0])
        f0_slope = 0.0
    else:
        f0_mean, f0_std, f0_max, f0_slope = 0.0, 0.0, 0.0, 0.0

    # 16-dim normalized numeric vector for neural classifier fusion
    vec = np.array([
        np.clip(duration / 5.0, 0.0, 2.0),
        rms,
        zcr * 5.0,
        centroid / 4000.0,
        bw / 4000.0,
        rolloff / 8000.0,
        flatness * 4.0,
        low_ratio,
        mid_ratio,
        high_ratio,
        np.clip(rms_std, 0.0, 3.0),
        f0_mean / 1000.0,
        f0_std / 500.0,
        f0_max / 1500.0,
        np.clip(f0_slope, -1.5, 1.5),
        1.0 if len(f0s) >= 2 else 0.0,
    ], dtype=np.float32)

    # Intuitive intonation tag
    if len(f0s) < 2 and high_ratio > 0.45:
        intonation = "嘶声/气音为主"
    elif len(f0s) < 2 and low_ratio > 0.45:
        intonation = "低频震动/呼噜"
    elif f0_slope > 0.12:
        intonation = "尾音上扬（询问/讨要）"
    elif f0_slope < -0.12:
        intonation = "尾音下沉（抱怨/宣告）"
    else:
        intonation = "音高平稳（持续表达）"

    return {
        "vector": vec,
        "duration_s": round(duration, 2),
        "pitch_hz": round(f0_mean, 1),
        "pitch_max_hz": round(f0_max, 1),
        "pitch_slope": round(f0_slope, 3),
        "centroid_hz": round(centroid, 0),
        "low_ratio": round(low_ratio, 3),
        "mid_ratio": round(mid_ratio, 3),
        "high_ratio": round(high_ratio, 3),
        "intonation": intonation,
    }


def compute_mel_spectrogram_grid(
    wav: np.ndarray,
    sr: int = TARGET_SR,
    n_mels: int = 48,
    max_cols: int = 140,
) -> list[list[float]]:
    """Compute compact log-mel spectrogram matrix [n_mels, cols] normalized to [0, 1] for UI canvas."""
    if len(wav) < 256:
        return [[0.0] * 16 for _ in range(n_mels)]

    n_fft = 1024
    hop = max(128, len(wav) // max_cols)
    freqs, _, Zxx = signal.stft(wav, fs=sr, nperseg=n_fft, noverlap=max(0, n_fft - hop))
    power = (np.abs(Zxx) ** 2)

    # Mel filterbank (60Hz to 9000Hz — sweet spot for feline vocalizations)
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(60.0), hz_to_mel(min(9000.0, sr / 2.0)), n_mels + 2)
    hz_pts = mel_to_hz(mels)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(f_c - f_l, 1e-6)
        down = (f_r - freqs) / max(f_r - f_c, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, down))

    mel_spec = fb @ power
    log_mel = np.log10(mel_spec + 1e-6)
    lo = np.percentile(log_mel, 5)
    hi = np.percentile(log_mel, 99.5)
    norm = np.clip((log_mel - lo) / max(hi - lo, 1e-4), 0.0, 1.0)

    # Downsample columns if still > max_cols
    if norm.shape[1] > max_cols:
        idx = np.linspace(0, norm.shape[1] - 1, max_cols).astype(int)
        norm = norm[:, idx]

    return np.round(norm, 3).tolist()
