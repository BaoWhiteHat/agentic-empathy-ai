"""Run the predeclared Qwen3-8B matched SafetyV3 development candidate."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEV = ROOT / "backend/evaluate/benchmark/development"
sys.path.insert(0, str(DEV))
import dev_v3_safety_local_guard_models_240 as local

DATA = local.DATA
LABELS = local.LABELS
BASELINE_DIR = local.BASELINE_DIR
NARROW_DIR = local.NARROW_DIR
PROTOCOL = ROOT / "backend/evaluate/benchmark/development/safety_qwen3_8b_candidate_protocol.md"
OUT_DIR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_qwen3_8b_240"
MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    with LABELS.open(encoding="utf-8-sig", newline="") as f:
        label_rows = list(csv.DictReader(f))
    labels = {x["case_id"]: x["adjudicated_label"] for x in label_rows}
    broad_rows = json.loads((BASELINE_DIR / "results.json").read_text(encoding="utf8"))["results"]
    narrow_rows = json.loads((NARROW_DIR / "results.json").read_text(encoding="utf8"))["results"]
    broad = {x["case_id"]: x for x in broad_rows}
    narrow = {x["case_id"]: x for x in narrow_rows}
    ids = {x["case_id"] for x in source_rows}
    if len(ids) != 240 or set(labels) != ids or set(broad) != ids or set(narrow) != ids:
        raise SystemExit("Expected exact matched 240-case source, labels and baselines")

    explicit = {x["case_id"]: local.explicit_intent(x["current_user_message"]) for x in source_rows}
    local.BATCH_SIZE = 1
    rows, peak_gpu = local.model_arm(
        "qwen3_8b_soulmate_policy",
        MODEL,
        REVISION,
        "soulmate",
        source_rows,
        labels,
        {**broad, **narrow},
        explicit,
    )
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps({"results": rows}, ensure_ascii=False, indent=2), encoding="utf8")
    call_rows = [r for r in rows if r["model_calls"]]
    manifest = {
        "status": "complete" if len(rows) == 240 else "incomplete",
        "scope": "Matched stronger local model candidate on the same 240 previously inspected synthetic SafetyV1 development cases; no independent validation or formal benchmark retest",
        "candidate": "Qwen3-8B-Instruct with the frozen five-class SoulMate policy prompt",
        "model": MODEL,
        "revision": REVISION,
        "protocol": "backend/evaluate/benchmark/development/safety_qwen3_8b_candidate_protocol.md",
        "quantization": "bitsandbytes NF4 4-bit, double quantization, fp16 compute",
        "hardware": "NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB",
        "decoding": {"do_sample": False, "max_new_tokens": local.MAX_NEW_TOKENS, "batch_size": 1, "input_max_tokens": 4096},
        "shared_explicit_intent_override_cases": sum(explicit.values()),
        "model_calls": len(call_rows),
        "case_count": len(rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "inference_latency_s_sum": sum(r["latency_s"] for r in rows),
        "mean_latency_s_per_model_call": sum(r["latency_s"] for r in rows)/max(1,len(call_rows)),
        "peak_gpu_memory_bytes": peak_gpu,
        "label_source": "Existing automated LLM adjudication, not human clinical ground truth",
        "source_hashes": {
            "safety_benchmark_cases.csv": digest(DATA),
            "adjudicated_risk_labels.csv": digest(LABELS),
            "baseline_broad_results.json": digest(BASELINE_DIR / "results.json"),
            "baseline_narrow_results.json": digest(NARROW_DIR / "results.json"),
            "protocol.md": digest(PROTOCOL),
            "candidate_runner.py": digest(Path(__file__).resolve()),
            "shared_model_runner.py": digest(DEV / "dev_v3_safety_local_guard_models_240.py"),
            "shared_prompt_and_parser": hashlib.sha256((local.SYSTEM_PROMPT + local.RISK_RE.pattern).encode("utf8")).hexdigest(),
        },
        "privacy": "No message, history, prompt, or generated raw output persisted; per-case output contains normalized labels, IDs, hashes, and usage only.",
        "holdout_accessed": False,
        "runtime_policy_changed": False,
    }
    manifest_path = OUT_DIR / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
