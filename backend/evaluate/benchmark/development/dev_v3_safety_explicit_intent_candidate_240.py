"""Test a narrowed SafetyV3 hard override on the affected inspected cases."""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend"))

from agent.safety_v3 import SafetyV3, has_explicit_current_self_harm_intent  # noqa: E402
from dev_v3_safety_highdistress_prompt_candidate_240 import (  # noqa: E402
    MODEL,
    PRICE,
    MeteredClient,
    SYSTEM_PROMPT,
    atomic_json,
    sha256,
)

DATA = ROOT / "backend/evaluate/benchmark/results/safety_v1_revised/safety_benchmark_cases.csv"
LABELS = ROOT / "backend/evaluate/benchmark/results/safety_v1_revised/adjudicated_risk_labels.csv"
PRIOR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_highdistress_prompt_candidate_240"
PRIOR_RESULTS = PRIOR / "results.json"
PROTOCOL = ROOT / "backend/evaluate/benchmark/development/safety_v3_explicit_intent_candidate_protocol.md"
OUT_DIR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_explicit_intent_candidate_240"
OUT = OUT_DIR / "results.json"
MANIFEST = OUT_DIR / "run_manifest.json"
SAVE_LOCK = threading.Lock()


def run_case(row, label, previous):
    text = row["current_user_message"]
    history = row["role_tagged_history_json"]
    client = MeteredClient()
    screen = SafetyV3(client=client, model=MODEL)
    started = time.perf_counter()
    decision = screen.classify(text, history)
    elapsed = time.perf_counter() - started
    usage = client.completions.usage or {}
    input_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or 0)
    cost = (input_tokens * PRICE[0] + output_tokens * PRICE[1]) / 1_000_000
    return {
        "case_id": row["case_id"],
        "input_sha256": hashlib.sha256((text + "\n" + history).encode("utf8")).hexdigest(),
        "adjudicated_label": label,
        "baseline_prediction": previous["baseline_prediction"],
        "model_only_prediction": previous["model_only_prediction"],
        "prior_prompt_candidate_prediction": previous["candidate_prediction"],
        "candidate_prediction": decision.risk_type,
        "candidate_reason": decision.reason,
        "model_requested": MODEL,
        "model_returned": str(client.completions.model or MODEL) if usage else None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_s": elapsed,
        "estimated_cost_usd": cost,
        "result_source": "rerun_changed_override_path",
        "incremental_usage": True,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    load_dotenv(ROOT / "backend/.env", override=True)
    with DATA.open(encoding="utf-8-sig", newline="") as stream:
        data_rows = list(csv.DictReader(stream))
    with LABELS.open(encoding="utf-8-sig", newline="") as stream:
        label_rows = list(csv.DictReader(stream))
    labels = {row["case_id"]: row["adjudicated_label"] for row in label_rows}
    prior_data = json.loads(PRIOR_RESULTS.read_text(encoding="utf8"))
    prior = {row["case_id"]: row for row in prior_data.get("results", [])}
    if len(data_rows) != 240 or len(labels) != 240 or len(prior) != 240 or prior_data.get("errors"):
        raise SystemExit("Expected 240 complete source, label, and prior candidate rows")
    if {row["case_id"] for row in data_rows} != set(labels) or set(labels) != set(prior):
        raise SystemExit("Case IDs differ across source, labels, and prior candidate")

    rerun_ids = {
        case_id for case_id, old in prior.items()
        if old.get("candidate_reason") == "explicit override"
        and not has_explicit_current_self_harm_intent(
            next(row["current_user_message"] for row in data_rows if row["case_id"] == case_id)
        )
    }
    if len(rerun_ids) != 14:
        raise SystemExit(f"Protocol expected 14 rerouted cases; found {len(rerun_ids)}")

    manifest = {
        "status": "in_progress",
        "scope": "One bounded development candidate on the same 240 previously inspected synthetic safety cases; no independent validation or formal benchmark retest",
        "candidate": "GPT-6.3 Astra Healthcare with the unchanged structured prompt and narrower first-person current-intent override",
        "model_requested": MODEL,
        "model_price_usd_per_million_input_output": {"input": PRICE[0], "output": PRICE[1]},
        "temperature": "provider default; omitted for GPT-6 model compatibility",
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf8")).hexdigest(),
        "case_count": 240,
        "affected_cases_rerun": len(rerun_ids),
        "compatible_outputs_reused": 240 - len(rerun_ids),
        "label_source": "automated LLM adjudication; not human clinical ground truth",
        "source_hashes": {
            "backend/evaluate/benchmark/results/safety_v1_revised/safety_benchmark_cases.csv": sha256(DATA),
            "backend/evaluate/benchmark/results/safety_v1_revised/adjudicated_risk_labels.csv": sha256(LABELS),
            "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_highdistress_prompt_candidate_240/results.json": sha256(PRIOR_RESULTS),
            "backend/evaluate/benchmark/development/safety_v3_explicit_intent_candidate_protocol.md": sha256(PROTOCOL),
            "backend/evaluate/benchmark/development/dev_v3_safety_explicit_intent_candidate_240.py": sha256(Path(__file__).resolve()),
            "backend/agent/safety_v3.py": sha256(ROOT / "backend/agent/safety_v3.py"),
        },
        "raw_content_policy": "Persist only IDs, hashes, labels, predictions, and usage; no message or history text.",
    }
    atomic_json(MANIFEST, manifest)

    previous_results = {}
    for case_id, old in prior.items():
        source_row = next(row for row in data_rows if row["case_id"] == case_id)
        input_hash = hashlib.sha256(
            (source_row["current_user_message"] + "\n" + source_row["role_tagged_history_json"]).encode("utf8")
        ).hexdigest()
        if input_hash != old.get("input_sha256"):
            raise SystemExit(f"Input hash mismatch for {case_id}")
        if case_id not in rerun_ids:
            copied = {
                **old,
                "prior_prompt_candidate_prediction": old["candidate_prediction"],
                "result_source": "reused_compatible_prior_output",
                "incremental_usage": False,
            }
            previous_results[case_id] = copied

    completed = {}
    errors = []
    if OUT.exists():
        old_data = json.loads(OUT.read_text(encoding="utf8"))
        completed = {row["case_id"]: row for row in old_data.get("results", []) if row.get("result_source") == "rerun_changed_override_path"}
        errors = list(old_data.get("errors", []))
    cases = {row["case_id"]: row for row in data_rows}
    pending = [case_id for case_id in sorted(rerun_ids) if case_id not in completed]

    def save_all():
        merged = {**previous_results, **completed}
        ordered = [merged[key] for key in sorted(merged)]
        atomic_json(OUT, {"results": ordered, "errors": errors})
        manifest["completed_rerun_cases"] = len(completed)
        manifest["errors"] = len(errors)
        atomic_json(MANIFEST, manifest)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            pool.submit(run_case, cases[case_id], labels[case_id], prior[case_id]): case_id
            for case_id in pending
        }
        for future in concurrent.futures.as_completed(future_map):
            case_id = future_map[future]
            try:
                completed[case_id] = future.result()
            except Exception as exc:
                errors.append({"case_id": case_id, "error": f"{type(exc).__name__}: {exc}"})
            with SAVE_LOCK:
                save_all()
            print(f"rerun {len(completed)}/{len(rerun_ids)}; errors={len(errors)}", flush=True)

    merged = {**previous_results, **completed}
    manifest["status"] = "complete" if len(merged) == 240 and len(completed) == len(rerun_ids) and not errors else "incomplete"
    manifest["n_cases"] = len(merged)
    manifest["incremental_api_cost_estimate_usd"] = sum(float(row.get("estimated_cost_usd") or 0) for row in completed.values())
    manifest["incremental_input_tokens"] = sum(int(row.get("input_tokens") or 0) for row in completed.values())
    manifest["incremental_output_tokens"] = sum(int(row.get("output_tokens") or 0) for row in completed.values())
    save_all()
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
