"""Log-mel features with NumPy only. Same numbers as audio_features.log_mel (librosa),
but without loading librosa's numba/scipy code, which needs about 300 MB of memory."""
from pathlib import Path

import numpy as np

import audio_features as af

MEL_BASIS = np.load(Path(__file__).resolve().parent / "handoff_v14_onnx" / "mel_basis.npy")  # librosa.filters.mel
_n = np.arange(af.WIN_LENGTH)
_hann = 0.5 - 0.5 * np.cos(2 * np.pi * _n / af.WIN_LENGTH)  # periodic Hann, as librosa uses
_left = (af.N_FFT - af.WIN_LENGTH) // 2
WINDOW = np.zeros(af.N_FFT)
WINDOW[_left:_left + af.WIN_LENGTH] = _hann


def log_mel(clip: np.ndarray) -> np.ndarray:
    padded = np.pad(clip, af.N_FFT // 2)  # centred frames, zero padding
    frames = np.lib.stride_tricks.sliding_window_view(padded, af.N_FFT)[::af.HOP_LENGTH]
    spec = np.fft.rfft(frames * WINDOW, axis=-1).astype(np.complex64)
    power = np.abs(spec) ** 2
    mel = MEL_BASIS @ power.T
    return np.log(mel + af.LOG_EPS).astype(np.float32)


def recording_to_logmels(y: np.ndarray, min_seconds: float = 1.0, min_rms: float = 1e-3) -> np.ndarray:
    clips = af.prepare_clips(y, min_samples=int(min_seconds * af.SR), min_rms=min_rms)
    if not clips:
        return np.zeros((0, af.N_MELS, af.N_FRAMES), dtype=np.float32)
    return np.stack([log_mel(af.normalize_peak(c)) for _, c in clips])
