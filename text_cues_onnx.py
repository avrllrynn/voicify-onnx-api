"""Beta scam check without PyTorch: faster-whisper for the words, bge-small on ONNX Runtime for the score.

Same steps and same classifier as text_cues.py, so the results match the full version.
Each step runs in its own short process, so its memory is fully returned afterwards (512 MB plan).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import text_cues as tc

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("VOICIFY_TEXT_MODELS", HERE / "text_models"))
ASR_SIZE = os.environ.get("VOICIFY_ASR_MODEL", "base.en")
THREADS = int(os.environ.get("VOICIFY_CPU_THREADS", "2"))


class OnnxScamClassifier(tc.ScamScriptClassifier):
    """The same logistic regression, with the bge-small embedding computed by ONNX Runtime."""

    def __init__(self, path: Path = tc.CLASSIFIER, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        self.coef = np.asarray(cfg["coef"], dtype=np.float64)
        self.intercept, self.platt_a, self.platt_b = cfg["intercept"], cfg["platt_a"], cfg["platt_b"]
        self.threshold, self.version = cfg["threshold"], cfg["version"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = THREADS
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(model_dir / "bge" / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(model_dir / "bge" / "tokenizer.json"))
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding()
        self.encoder = self

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        batch = self.tokenizer.encode_batch(texts)
        ids = np.array([b.ids for b in batch], dtype=np.int64)
        mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
        hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        emb = hidden[:, 0]  # bge uses the first token
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def transcribe(audio: np.ndarray) -> str:
    from faster_whisper import WhisperModel
    path = MODEL_DIR / "whisper" if (MODEL_DIR / "whisper").exists() else ASR_SIZE
    model = WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=THREADS)
    segments, _ = tc.transcribe_segments(model, audio)
    return " ".join(s.text.strip() for s in segments).strip()


def classify(text: str) -> dict:
    clf = OnnxScamClassifier()
    cues = tc.score_text(text)
    p = float(clf.probability([text])[0]) if text else 0.0
    return {"transcript": text, "similarity_score": round(100 * p, 1),
            "flagged": p >= clf.threshold, "threshold": round(100 * clf.threshold, 1),
            "cue_score": cues["similarity_score"], "categories_matched": cues["categories_matched"],
            "matched_cues": cues["matched_cues"], "asr_model": ASR_SIZE, "classifier_version": clf.version}


def _run(args: list[str], stdin: str = "", timeout: int = 150) -> str:
    out = subprocess.run([sys.executable, str(HERE / "text_cues_onnx.py"), *args], input=stdin,
                         capture_output=True, text=True, timeout=timeout, check=True)
    return out.stdout


def analyze(audio_npy: Path) -> dict:
    """Transcribe, then classify, each in a fresh process. `audio_npy` holds 16 kHz float32 audio."""
    t = time.perf_counter()
    text = json.loads(_run(["asr", str(audio_npy)]))["transcript"]
    result = json.loads(_run(["classify"], stdin=text))
    result["seconds"] = round(time.perf_counter() - t, 3)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "asr":
        print(json.dumps({"transcript": transcribe(np.load(sys.argv[2]))}))
    elif sys.argv[1] == "classify":
        print(json.dumps(classify(sys.stdin.read())))
