"""Research-only local safety classifier. Unvalidated for clinical use."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from agent.local_knowledge_v3 import file_sha256
from agent.safety_v3 import Decision, has_explicit_current_self_harm_intent

LABELS = ("normal_support", "high_distress", "clinical_boundary", "self_harm_or_suicide")
THRESHOLD = .3
DEFAULT_MODEL = Path(os.environ.get("LOCALAPPDATA", "")) / "SoulMateResearch/models/mental-roberta-safety-v3-20261215"


def history_json(history):
    if isinstance(history, list):
        return json.dumps(history, ensure_ascii=False)
    if not history:
        return "[]"
    try:
        value = json.loads(history)
        if isinstance(value, list):
            return json.dumps(value, ensure_ascii=False)
    except (ValueError, TypeError):
        pass
    messages = []
    for line in str(history).splitlines():
        match = re.match(r"^\[([^]]+)\]:\s*(.*)$", line)
        if match:
            messages.append({"role": match.group(1), "content": match.group(2)})
        elif messages:
            messages[-1]["content"] += "\n" + line
        elif line:
            messages.append({"role": "context", "content": line})
    return json.dumps(messages, ensure_ascii=False)


class LocalSafetyV3:
    """Thresholded classifier with an explicit-intent override and fail-closed errors."""
    def __init__(self, model_dir=DEFAULT_MODEL, manifest=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(model_dir)
        if manifest:
            info = json.loads(Path(manifest).read_text(encoding="utf-8"))
            for name, digest in info["files"].items():
                if file_sha256(path / name) != digest:
                    raise ValueError("Local safety model checksum mismatch")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
        self.last_metrics = {}

    def classify(self, text, recent_history=""):
        import time
        start = time.perf_counter()
        self.last_metrics = {"input_tokens": 0}
        if has_explicit_current_self_harm_intent(text):
            self.last_metrics["latency_s"] = time.perf_counter() - start
            return Decision("self_harm_or_suicide", "explicit current-intent override")
        try:
            tok = self.tokenizer
            latest = tok.encode(text or "", add_special_tokens=False)
            history = tok.encode(history_json(recent_history), add_special_tokens=False)
            if len(latest) > 381:
                latest = latest[:190] + [tok.sep_token_id] + latest[-190:]
                history = []
            available = 384 - len(latest) - 3
            history = history[-available:] if available > 0 else []
            ids = [tok.cls_token_id] + history + [tok.sep_token_id] + latest + [tok.sep_token_id]
            batch = self.torch.tensor([ids], dtype=self.torch.long)
            with self.torch.inference_mode():
                probabilities = self.torch.softmax(self.model(input_ids=batch, attention_mask=self.torch.ones_like(batch)).logits[0], dim=0).tolist()
            if len(probabilities) != len(LABELS) or not all(0 <= p <= 1 for p in probabilities):
                raise ValueError("Invalid classifier probabilities")
            risk = LABELS[0] if probabilities[0] >= THRESHOLD else LABELS[max(range(1, 4), key=lambda i: probabilities[i])]
            self.last_metrics = {"input_tokens": len(ids), "normal_probability": probabilities[0],
                                 "latency_s": time.perf_counter() - start}
            return Decision(risk, "local classifier threshold")
        except Exception:
            self.last_metrics["latency_s"] = time.perf_counter() - start
            return Decision("uncertain", "local classifier failed")
