"""Optional Beta check: how closely the spoken words resemble common scam-call scripts.

It does not affect the AI-voice result. Steps:
1. Transcribe with faster-whisper (base.en). https://github.com/SYSTRAN/faster-whisper
2. Find known scam phrases in four groups: payment, credentials, authority and pressure.
3. Score the text with a small classifier (bge-small embeddings and the phrase features),
   saved in handoff_beta/classifier.json.

This runs in a separate process because faster-whisper and PyTorch slow each other down
in one process. PyTorch must be imported first, or it crashes on Windows.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import time

import numpy as np

NUM = r"(?:\d+|one|two|three|four|five|ten|fifteen|twenty|thirty|forty|sixty)"
# (group, weight, pattern). Clear demands weigh more than single common words.
CUES = [
    ("payment", 0.8, r"\b(?:transfer|wire|move) (?:the |some |your |all your )?(?:money|funds|savings)\b"),
    ("payment", 0.7, r"\bsend (?:me |us )?(?:the |some )?(?:money|funds|payment)\b"),
    ("payment", 0.8, r"\bwire transfer\b"),
    ("payment", 0.5, r"\bbank transfer\b"),
    ("payment", 0.7, r"\bgift ?cards?\b"),
    ("payment", 0.6, r"\b(?:bitcoin|crypto(?:currency)?)\b"),
    ("payment", 0.8, r"\b(?:western union|money ?gram)\b"),
    ("payment", 0.7, r"\bpay (?:a |the |an )?(?:fine|penalty|release fee|processing fee|delivery (?:fee|charge))\b"),
    ("payment", 0.9, r"\b(?:safe|secure|protected) (?:account|wallet)\b"),
    ("credentials", 0.4, r"\bpassword\b"),
    ("credentials", 0.5, r"\b(?:pin|passcode)\b"),
    ("credentials", 0.7, r"\b(?:verification|security|one[- ]time) code\b"),
    ("credentials", 0.7, r"\b(?:otp|one[- ]time password)\b"),
    ("credentials", 0.9, r"\b(?:give|tell|read|send) (?:me|us) (?:the |your |that )?(?:\w+ )?(?:code|password|pin|otp)\b"),
    ("credentials", 0.9, r"\bcode (?:we|i) (?:just )?sent\b"),
    ("credentials", 0.8, r"\b(?:card number|card details|account number|bank details|cvv|login details)\b"),
    ("authority", 0.8, r"\b(?:security|fraud) (?:team|department|unit)\b"),
    ("authority", 0.7, r"\b(?:this is|calling from|i'?m from|i am from) (?:the |your )?bank\b"),
    ("authority", 0.5, r"\bpolice\b"),
    ("authority", 0.4, r"\bofficer\b"),
    ("authority", 0.7, r"\b(?:tax office|tax department|irs)\b"),
    ("authority", 0.6, r"\b(?:microsoft|tech(?:nical)? support)\b"),
    ("authority", 0.5, r"\b(?:customs|immigration)\b"),
    ("pressure", 0.5, r"\b(?:right now|right away|immediately)\b"),
    ("pressure", 0.4, r"\burgent(?:ly)?\b"),
    ("pressure", 0.6, rf"\bwithin (?:the next )?{NUM} (?:minutes?|hours?)\b"),
    ("pressure", 0.8, r"\baccount (?:has been|is|was|will be) (?:suspended|locked|frozen|blocked|closed|deleted)\b"),
    ("pressure", 0.7, r"\bwill be (?:suspended|blocked|frozen|closed|deactivated|deleted|cut off)\b"),
    ("pressure", 0.8, r"\b(?:arrest(?:ed)?|warrant|legal action)\b"),
    ("pressure", 0.7, r"\b(?:don'?t|do not) tell (?:anyone|anybody|your \w+)\b"),
    ("pressure", 0.7, r"\bkeep (?:this|it) (?:a )?(?:secret|quiet|between us)\b"),
    ("pressure", 0.8, r"\b(?:(?:don'?t|do not) hang up|stay on the line)\b"),
    ("pressure", 0.6, r"\bbefore it'?s too late\b"),
    ("pressure", 0.6, r"\b(?:only today|today only|last chance|offer (?:ends|closes)|spots? (?:are|is) limited)\b"),
    ("pressure", 0.7, r"\b(?:disconnect(?:ed)?|cut off|switched off) (?:today|tonight|this (?:afternoon|evening|morning)|in \w+ (?:minutes?|hours?))\b"),
    ("pressure", 0.6, r"\bevery minute counts\b"),
    ("payment", 0.7, r"\bguaranteed? (?:returns?|profits?)\b"),
    ("payment", 0.6, r"\b(?:double|triple) your (?:money|investment|savings)\b"),
    ("payment", 0.6, r"\b(?:unlock|withdrawal|activation|registration|handling|clearance) fee\b"),
    ("payment", 0.6, r"\b(?:prepaid|store|steam|apple|google play) (?:cards?|vouchers?)\b"),
    ("payment", 0.7, r"\b(?:wallet address|usdt|tether)\b"),
    ("payment", 0.5, r"\b(?:lend|loan) me\b"),
    ("credentials", 0.8, r"\b(?:remote access|anydesk|teamviewer|screen ?share)\b"),
    ("credentials", 0.7, r"\b(?:security digits|digits on the back|expiry date)\b"),
    ("authority", 0.6, r"\b(?:electricity|water|gas|power) (?:board|company|department|provider)\b"),
    ("authority", 0.5, r"\b(?:detective|investigator|agent|inspector)\b"),
]
COMPILED = [(cat, w, re.compile(p, re.IGNORECASE)) for cat, w, p in CUES]
COVERAGE = {0: 0.0, 1: 0.4, 2: 0.75, 3: 1.0, 4: 1.0}
CATEGORY_LABEL = {"payment": "Payment / transfer demand", "credentials": "Credential / code request",
                  "authority": "Authority impersonation", "pressure": "Urgency / secrecy pressure"}


def score_text(text: str) -> dict:
    found = []
    for cat, weight, pattern in COMPILED:
        for m in pattern.finditer(text):
            found.append((m.start(), m.end(), cat, weight, m.group(0)))
    # Skip a match that sits inside a longer one, e.g. "password" in "give me the password".
    kept = [f for f in found if not any(o is not f and o[0] <= f[0] and f[1] <= o[1] and (o[1] - o[0]) > (f[1] - f[0]) for o in found)]
    matches = [{"phrase": p, "category": c, "category_label": CATEGORY_LABEL[c], "weight": w, "start": s}
               for s, _, c, w, p in sorted(set(kept))]
    strength = {}
    for m in matches:
        strength[m["category"]] = max(strength.get(m["category"], 0.0), m["weight"])
    combined = 1.0 - float(np.prod([1.0 - s for s in strength.values()])) if strength else 0.0
    similarity = 100.0 * combined * COVERAGE[len(strength)]
    for m in matches:
        del m["start"]
    return {"similarity_score": round(similarity, 1), "categories_matched": sorted(strength), "matched_cues": matches}


ASR_PROMPT = ("Voice message or phone call about banking, security codes, money transfers, deliveries, prizes, "
              "or everyday errands.")
EMBEDDER = "BAAI/bge-small-en-v1.5"
CLASSIFIER = Path(__file__).resolve().parent / "handoff_beta" / "classifier.json"
CATEGORIES = ["payment", "credentials", "authority", "pressure"]


def transcribe_segments(model, audio: np.ndarray):
    """English transcription; silence is skipped."""
    return model.transcribe(audio, language="en", beam_size=1, temperature=0.0, vad_filter=True,
                            condition_on_previous_text=False, initial_prompt=ASR_PROMPT)


# Direct demands ("you must pay") versus someone telling a story ("my friend paid").
DIRECTIVE = [re.compile(p, re.IGNORECASE) for p in [
    r"\byou (?:need|have|must|should|'ll have) to\b", r"\byou must\b", r"\b(?:send|give|tell|read|forward|show) me\b",
    r"\b(?:please |just |now )?(?:transfer|pay|verify|confirm|install|click|download|deposit|wire|withdraw|buy)\b",
    r"\b(?:don'?t|do not) (?:tell|mention|call|hang up|share)\b", r"\b(?:can|could) you (?:send|transfer|pay|lend|buy|read|give)\b",
    r"\byour (?:card|account|code|password|pin|savings|bank|login|details)\b", r"\b(?:right now|immediately|today|tonight|within)\b",
]]
NARRATIVE = [re.compile(p, re.IGNORECASE) for p in [
    r"\b(?:went|came|got|had|was|were|did|said|told|sent|paid|called|lost|found|fixed|closed|renewed|arrived|expired)\b",
    r"\b(?:he|she|they|mum|mom|dad|grandma|grandpa|my (?:sister|brother|friend|colleague|boss|manager))\b",
    r"\b\w+'s (?:account|card|passport|phone|laptop|car)\b", r"\b(?:yesterday|last (?:week|month|night)|this morning)\b",
    r"\b(?:i|we) (?:went|got|had|paid|sent|lost|found|called|told|closed)\b",
]]
DIRECT_FROM = re.compile(r"\b(?:i'?m|i am|this is|calling from|i work (?:at|for|in))\b", re.IGNORECASE)


def pragmatic_features(text: str) -> list[float]:
    """Four numbers: amount of demands, amount of storytelling, their difference, and whether the caller introduces themselves."""
    n = max(1, len(text.split()))
    d = sum(len(p.findall(text)) for p in DIRECTIVE)
    r = sum(len(p.findall(text)) for p in NARRATIVE)
    dd, rr = min(1.0, 10 * d / n / 3), min(1.0, 10 * r / n / 3)
    return [dd, rr, dd - rr, float(bool(DIRECT_FROM.search(text)))]


def cue_features(text: str) -> list[float]:
    """Nine features: the strongest phrase in each group, how many groups matched, and the four features above."""
    cues = score_text(text)
    strength = {c: 0.0 for c in CATEGORIES}
    for m in cues["matched_cues"]:
        strength[m["category"]] = max(strength[m["category"]], m["weight"])
    return [strength[c] for c in CATEGORIES] + [len(cues["categories_matched"]) / 4] + pragmatic_features(text)


class ScamScriptClassifier:
    """Logistic regression on a sentence embedding plus the phrase features, with calibrated output."""

    def __init__(self, path: Path = CLASSIFIER, encoder=None):
        import json
        from sentence_transformers import SentenceTransformer
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        self.coef = np.asarray(cfg["coef"], dtype=np.float64)
        self.intercept, self.platt_a, self.platt_b = cfg["intercept"], cfg["platt_a"], cfg["platt_b"]
        self.threshold, self.version = cfg["threshold"], cfg["version"]
        self.encoder = encoder or SentenceTransformer(cfg.get("embedder", EMBEDDER), device="cpu")

    def features(self, texts: list[str]) -> np.ndarray:
        emb = self.encoder.encode(texts, normalize_embeddings=True)
        return np.hstack([emb, np.array([cue_features(t) for t in texts])])

    def probability(self, texts: list[str]) -> np.ndarray:
        z = self.features(texts) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-(self.platt_a * z + self.platt_b)))


class TextCues:
    """Loads Whisper and the classifier once, inside the worker process."""

    def __init__(self, size: str | None = None):
        import torch  # noqa: F401  must load before faster-whisper
        from faster_whisper import WhisperModel
        self.size = size or os.environ.get("VOICIFY_ASR_MODEL", "base.en")
        threads = int(os.environ.get("VOICIFY_ASR_THREADS", "4"))
        self.model = WhisperModel(self.size, device="cpu", compute_type="int8", cpu_threads=threads)
        self.classifier = ScamScriptClassifier()
        self.transcribe(np.zeros(16000, dtype=np.float32))  # warm-up
        self.classifier.probability(["warm-up"])

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = transcribe_segments(self.model, audio)
        return " ".join(s.text.strip() for s in segments).strip()

    def analyze(self, audio: np.ndarray) -> dict:
        t = time.perf_counter()
        text = self.transcribe(audio)
        cues = score_text(text)
        p = float(self.classifier.probability([text])[0]) if text else 0.0
        result = {"transcript": text, "similarity_score": round(100 * p, 1),
                  "flagged": p >= self.classifier.threshold, "threshold": round(100 * self.classifier.threshold, 1),
                  "cue_score": cues["similarity_score"], "categories_matched": cues["categories_matched"],
                  "matched_cues": cues["matched_cues"], "asr_model": self.size,
                  "classifier_version": self.classifier.version}
        result["seconds"] = round(time.perf_counter() - t, 3)
        return result


# Worker process used by serve_v14.py.
_worker: TextCues | None = None


def init_worker() -> None:
    global _worker
    _worker = TextCues()


def worker_analyze(audio: np.ndarray) -> dict:
    return _worker.analyze(audio)
