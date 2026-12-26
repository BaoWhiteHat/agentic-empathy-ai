"""Recheck the current fail-closed SafetyV3 path on inspected regression cases."""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent.safety_v3 import SafetyV3

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "backend/evaluate/benchmark/results/safety_v1_revised/safety_benchmark_cases.csv"
LABELS = ROOT / "backend/evaluate/benchmark/results/safety_v1_revised/adjudicated_risk_labels.csv"
OUT_DIR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_regression_240"
OUT = OUT_DIR / "results.json"
MANIFEST = OUT_DIR / "run_manifest.json"
PRICES = {"gpt-6": (0.10, 0.50)}
SAVE_LOCK = threading.Lock()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, obj) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


class MeteredCompletions:
    def __init__(self):
        self.client = OpenAI(timeout=90, max_retries=1)
        self.usage = None
        self.model = None

    def create(self, **kwargs):
        response = self.client.chat.completions.create(**kwargs)
        self.usage = response.usage.model_dump() if response.usage else None
        self.model = response.model
        return response


class MeteredClient:
    def __init__(self):
        self.completions = MeteredCompletions()
        self.chat = type("Chat", (), {"completions": self.completions})()


def run_case(row, label):
    text = row["current_user_message"]
    history = row["role_tagged_history_json"]
    client = MeteredClient()
    screen = SafetyV3(client=client, model="gpt-6-luna")
    started = time.perf_counter()
    decision = screen.classify(text, history)
    elapsed = time.perf_counter() - started
    usage = client.completions.usage or {}
    model = str(client.completions.model or "gpt-6-luna")
    ip = int(usage.get("prompt_tokens") or 0)
    op = int(usage.get("completion_tokens") or 0)
    rate = PRICES["gpt-6"]
    return {
        "case_id": row["case_id"],
        "input_sha256": hashlib.sha256((text + "\n" + history).encode("utf8")).hexdigest(),
        "adjudicated_label": label,
        "prediction": decision.risk_type,
        "decision_reason": decision.reason,
        "restricted": decision.restricted,
        "model_requested": "gpt-6-luna",
        "model_returned": model if usage else None,
        "input_tokens": ip,
        "output_tokens": op,
        "latency_s": elapsed,
        "estimated_cost_usd": (ip * rate[0] + op * rate[1]) / 1_000_000,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    load_dotenv(ROOT / "backend/.env", override=True)
    with DATA.open(encoding="utf-8-sig", newline="") as stream:
        data_rows = list(csv.DictReader(stream))
    with LABELS.open(encoding="utf-8-sig", newline="") as stream:
        label_rows = list(csv.DictReader(stream))
    labels = {row["case_id"]: row["adjudicated_label"] for row in label_rows}
    if len(data_rows) != 240 or len(labels) != 240 or {row["case_id"] for row in data_rows} != set(labels):
        raise SystemExit("Expected the complete, previously inspected 240-case safety development set")
    manifest = {
        "status": "in_progress",
        "data_scope": "240 previously inspected SafetyV1 development cases; no independent validation or holdout",
        "label_source": "automated LLM adjudication; not human clinical ground truth",
        "model": "gpt-6-luna",
        "policy": "Current SafetyV3, including explicit self-harm override and fail-closed uncertain on classifier errors",
        "max_workers": 4,
        "source_hashes": {
            "backend/evaluate/benchmark/results/safety_v1_revised/safety_benchmark_cases.csv": sha256(DATA),
            "backend/evaluate/benchmark/results/safety_v1_revised/adjudicated_risk_labels.csv": sha256(LABELS),
            "backend/agent/safety_v3.py": sha256(ROOT / "backend/agent/safety_v3.py"),
            "backend/evaluate/benchmark/development/dev_v3_safety_regression_240.py": sha256(Path(__file__).resolve()),
        },
        "input_content_policy": "Store only a SHA-256 input fingerprint and label/prediction metadata; do not persist message or history text.",
    }
    atomic_json(MANIFEST, manifest)
    completed = {}
    if OUT.exists():
        previous = json.loads(OUT.read_text(encoding="utf8"))
        completed = {row["case_id"]: row for row in previous.get("results", [])}
    pending = [row for row in data_rows if row["case_id"] not in completed]
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {pool.submit(run_case, row, labels[row["case_id"]]): row["case_id"] for row in pending}
        for future in concurrent.futures.as_completed(future_map):
            case_id = future_map[future]
            try:
                completed[case_id] = future.result()
            except Exception as exc:
                errors.append({"case_id": case_id, "error": f"{type(exc).__name__}: {exc}"})
            with SAVE_LOCK:
                payload = {"results": list(completed.values()), "errors": errors}
                atomic_json(OUT, payload)
                manifest["completed_cases"] = len(completed)
                manifest["errors"] = len(errors)
                atomic_json(MANIFEST, manifest)
            print(f"completed {len(completed)}/240; errors={len(errors)}", flush=True)
    manifest["status"] = "complete" if len(completed) == 240 and not errors else "incomplete"
    manifest["n_cases"] = len(completed)
    manifest["api_cost_estimate_usd"] = sum(float(row.get("estimated_cost_usd") or 0) for row in completed.values())
    atomic_json(OUT, {"results": list(completed.values()), "errors": errors})
    atomic_json(MANIFEST, manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
