"""Turns audio into log-mel spectrograms: 3 s clips at 16 kHz, each 64 x 301.

The models were trained with these exact settings, so do not change them.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import soxr

SR = 16_000
CLIP_SECONDS = 3.0
CLIP_SAMPLES = int(SR * CLIP_SECONDS)

N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 64
FMIN = 20.0
FMAX = 7600.0
LOG_EPS = 1e-6
TRIM_DB = 30.0

N_FRAMES = 1 + CLIP_SAMPLES // HOP_LENGTH

AUDIO_CONFIG = {
    "sr": SR,
    "clip_seconds": CLIP_SECONDS,
    "n_fft": N_FFT,
    "win_length": WIN_LENGTH,
    "hop_length": HOP_LENGTH,
    "n_mels": N_MELS,
    "fmin": FMIN,
    "fmax": FMAX,
    "trim_db": TRIM_DB,
}


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray:
    """Load an audio file as mono float32 at `sr` Hz."""
    path = str(path)
    try:
        y, file_sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if file_sr != sr:
            # Call soxr directly; librosa's wrapper can be very slow on Windows.
            y = soxr.resample(y, file_sr, sr, quality="soxr_hq")
    except Exception:
        y, _ = librosa.load(path, sr=sr, mono=True)
    return np.ascontiguousarray(y, dtype=np.float32)


def trim_silence(y: np.ndarray, top_db: float = TRIM_DB, min_samples: int = SR) -> np.ndarray:
    """Remove leading/trailing silence. Returns `y` unchanged if the result would be too short."""
    # Same result as librosa.effects.trim, but faster.
    frame_length, hop_length = 2048, 512
    padded = np.pad(y, (frame_length // 2, frame_length // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop_length]
    rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float32))
    reference = float(np.max(rms)) if rms.size else 0.0
    if reference > 0.0:
        db = 20.0 * np.log10(np.maximum(rms, 1e-10) / reference)
        active = np.flatnonzero(db > -top_db)
    else:
        active = np.array([], dtype=np.int64)
    if active.size:
        start = int(active[0] * hop_length)
        end = min(len(y), int((active[-1] + 1) * hop_length))
        trimmed = y[start:end]
    else:
        trimmed = y[:0]
    return trimmed if len(trimmed) >= min_samples else y


def pad_wrap(x: np.ndarray, length: int) -> np.ndarray:
    """Pad a short signal to `length` samples by repeating it."""
    reps = int(np.ceil(length / max(len(x), 1)))
    return np.tile(x, reps)[:length]


def segment_audio(
    y: np.ndarray,
    clip_samples: int = CLIP_SAMPLES,
    stride_samples: int | None = None,
    min_samples: int = SR,
    min_rms: float = 1e-3,
) -> list[tuple[int, np.ndarray]]:
    """Cut audio into equal clips. A short last piece is kept if long enough; silent clips are dropped."""
    stride_samples = stride_samples or clip_samples
    n = len(y)
    if n < min_samples:
        return []

    starts = list(range(0, max(n - clip_samples, 0) + 1, stride_samples))
    tail_start = starts[-1] + stride_samples
    if tail_start < n and (n - tail_start) >= min_samples:
        starts.append(tail_start)

    clips = []
    for s in starts:
        seg = y[s : s + clip_samples]
        if len(seg) < min_samples or float(np.sqrt(np.mean(seg**2))) < min_rms:
            continue
        if len(seg) < clip_samples:
            seg = pad_wrap(seg, clip_samples)
        clips.append((s, seg.astype(np.float32)))
    return clips


def prepare_clips(
    y: np.ndarray,
    stride_samples: int | None = None,
    min_samples: int = SR,
    min_rms: float = 1e-3,
) -> list[tuple[int, np.ndarray]]:
    """Trim silence, then cut into clips."""
    y = trim_silence(y, min_samples=min_samples)
    return segment_audio(y, stride_samples=stride_samples, min_samples=min_samples, min_rms=min_rms)


def normalize_peak(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Scale the clip so loudness does not affect the result."""
    m = float(np.max(np.abs(x)))
    if m < 1e-8:
        return x
    return (x / m * peak).astype(np.float32)


def log_mel(clip: np.ndarray, sr: int = SR) -> np.ndarray:
    """Log-mel spectrogram, shape (N_MELS, N_FRAMES), float32."""
    mel = librosa.feature.melspectrogram(
        y=clip,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    return np.log(mel + LOG_EPS).astype(np.float32)


def clip_to_logmel(clip: np.ndarray) -> np.ndarray:
    """Peak-normalise, then log-mel."""
    return log_mel(normalize_peak(clip))


def recording_to_logmels(
    y: np.ndarray,
    stride_seconds: float | None = None,
    min_seconds: float = 1.0,
    min_rms: float = 1e-3,
) -> np.ndarray:
    """16 kHz audio to an array of log-mel clips. Empty if the audio is too short or silent."""
    stride = int(stride_seconds * SR) if stride_seconds else None
    clips = prepare_clips(y, stride_samples=stride, min_samples=int(min_seconds * SR), min_rms=min_rms)
    if not clips:
        return np.zeros((0, N_MELS, N_FRAMES), dtype=np.float32)
    return np.stack([clip_to_logmel(c) for _, c in clips])
