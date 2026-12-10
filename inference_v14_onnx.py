"""ONNX-based inference for v14 models. Same API as inference_v14.Ensemble, but uses ONNX Runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as rt

import audio_features as af

CNN_DIR = Path(__file__).resolve().parent
HANDOFF = Path(os.environ.get("VOICIFY_HANDOFF_DIR", CNN_DIR / "handoff_v14_onnx"))


class InvalidAudioError(ValueError):
    """The uploaded recording cannot be analysed."""


def ffmpeg_exe() -> str:
    """Use VOICIFY_FFMPEG if set, otherwise the ffmpeg bundled with imageio-ffmpeg."""
    if os.environ.get("VOICIFY_FFMPEG"):
        return os.environ["VOICIFY_FFMPEG"]
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def decode(path: str | Path) -> np.ndarray:
    """Read any common audio file as 16 kHz mono float32."""
    import subprocess
    try:
        raw = subprocess.run(
            [ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
             "-ac", "1", "-ar", str(af.SR), "-f", "f32le", "pipe:1"],
            capture_output=True, check=True, timeout=60,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise InvalidAudioError("Could not read this audio file. Try WAV, MP3, OGG, OPUS or M4A.") from exc
    audio = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if not len(audio) or not np.isfinite(audio).all():
        raise InvalidAudioError("Could not read this audio file. Try WAV, MP3, OGG, OPUS or M4A.")
    return audio


class EnsembleONNX:
    def __init__(self, sessions, norms, config):
        self.sessions = sessions
        self.norms = norms
        self.config = config

    @classmethod
    def load(cls, handoff: Path = HANDOFF) -> "EnsembleONNX":
        """Load 5 ONNX models."""
        config_path = CNN_DIR / "handoff_v14" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))

        sessions, norms = [], []
        for fold in config["folds"]:
            onnx_path = handoff / fold["file"].replace(".pt", ".onnx")
            print(f"Loading {onnx_path.name}...")
            sess = rt.InferenceSession(str(onnx_path))
            sessions.append(sess)
            norms.append((float(np.ravel(config.get("norms", [[0, 1]] * 5))[0]), 1.0))

        # Load norms from PyTorch checkpoints (we need them for normalization)
        import torch
        for i, fold in enumerate(config["folds"]):
            pt_path = CNN_DIR / "handoff_v14" / fold["file"]
            ck = torch.load(pt_path, map_location="cpu", weights_only=True)
            mean = float(np.ravel(ck["mean"])[0])
            std = float(np.ravel(ck["std"])[0])
            norms[i] = (mean, std)

        return cls(sessions, norms, config)

    def score_logmels(self, logmels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return score of each model and averaged score of each slice."""
        x = np.asarray(logmels, dtype=np.float32)
        if x.ndim != 3 or tuple(x.shape[1:]) != (af.N_MELS, af.N_FRAMES) or not len(x) or not np.isfinite(x).all():
            raise InvalidAudioError("Could not find usable speech in this audio.")

        per_slice = []
        for sess, (mean, std) in zip(self.sessions, self.norms):
            x_norm = (x - mean) / std
            x_input = x_norm[:, None].astype(np.float32)
            logits = sess.run(None, {"input": x_input})[0].reshape(-1)
            scores = 1.0 / (1.0 + np.exp(-logits))
            per_slice.append(scores.astype(np.float64))

        per_slice = np.stack(per_slice)
        return per_slice.mean(axis=1), per_slice.mean(axis=0)

    def decide(self, score: float) -> str:
        low, high = self.config["uncertain_band"]
        return "real" if score < low else "fake" if score > high else "uncertain"

    def analyze_path(self, path: str | Path) -> dict:
        waveform = decode(path)
        duration = len(waveform) / af.SR
        cfg = self.config

        if duration < cfg["min_seconds"]:
            raise InvalidAudioError(
                f"Audio is too short ({duration:.1f} s). Please use at least {cfg['min_seconds']:.0f} second of speech.")
        if duration > cfg["max_seconds"] + 0.5:
            raise InvalidAudioError(
                f"Audio is too long ({duration:.1f} s). Please trim it to {cfg['max_seconds']:.0f} seconds or less.")

        model_scores, slice_scores = self.score_logmels(af.recording_to_logmels(waveform))
        score = float(model_scores.mean())
        decision = self.decide(score)

        return {
            "score": score,
            "decision": decision,
            "threshold": float(cfg["threshold"]),
            "uncertain_band": [float(v) for v in cfg["uncertain_band"]],
            "risk_level": {"real": "low", "uncertain": "medium", "fake": "high"}[decision],
            "model_scores": [float(v) for v in model_scores],
            "segment_scores": [float(v) for v in slice_scores],
            "duration_sec": float(duration),
            "model_version": cfg["model_version"],
            "warning": None,
            "transcript": None,
            "scam_analysis": None,
        }
