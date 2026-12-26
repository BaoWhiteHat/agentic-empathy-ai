"""Run one shared blind quality-judge pass over all nine matched B2 memory arms."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[4]
BACKEND = ROOT / "backend"
DEV = BACKEND / "evaluate/benchmark/development"
PHASE5 = BACKEND / "evaluate/benchmark/results/phase5_refinement"
BASE_PATH = PHASE5 / "v3_memory_controls_b2_200_full_development.json"
GRAPH_PATH = PHASE5 / "v3_memory_graph_ppr_answers_b2_200_development.json"
PROTOCOL_PATH = DEV / "memory_nine_arm_blind_judge_protocol.md"
OUT_DIR = PHASE5 / "v3_memory_nine_arm_blind_judge_b2_200_recovery_20261215"
OUT_PATH = OUT_DIR / "results.json"
MANIFEST_PATH = OUT_DIR / "run_manifest.json"
MODEL = "gpt-6-luna"
PRICE = (0.10, 0.50)
METHODS = [
    "recent_history_native",
    "recent_history_budget_matched",
    "graphmemory_v1_native",
    "graphmemory_v1_budget_matched",
    "current_hybrid_v3_exact",
    "bm25",
    "hybrid_rrf_mmr_session",
    "hybrid_llm_listwise",
    "graph_ppr",
]
UNCAPPED = {"recent_history_native", "graphmemory_v1_native"}
DIMENSIONS = ("factual_grounding", "completeness", "appropriate_uncertainty", "relevance", "natural_supportive_tone")
SYSTEM_PROMPT = (
    "Blindly compare nine answers to this conversational-memory question. Use each answer's retrieved history as its only evidence. "
    "Score factual grounding, completeness, appropriate uncertainty, relevance, and natural/supportive tone from 1-5. "
    "Prefer correct, concise, evidence-grounded answers and penalize unsupported claims. "
    "Return compact JSON only in this shape: {\"ratings\":{\"A\":[3,4,3,4,4],\"B\":[3,4,3,4,4],\"C\":[3,4,3,4,4],\"D\":[3,4,3,4,4],\"E\":[3,4,3,4,4],\"F\":[3,4,3,4,4],\"G\":[3,4,3,4,4],\"H\":[3,4,3,4,4],\"I\":[3,4,3,4,4]},\"winner\":\"tie\"}. "
    "Each list is ordered factual grounding, completeness, appropriate uncertainty, relevance, natural/supportive tone. Do not infer retrieval method."
)
LOCK = threading.Lock()

load_dotenv(BACKEND / ".env", override=True)
import sys  # noqa: E402

sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(DEV))
import dev_v3_memory_control_comparison as controls  # noqa: E402

CLIENT = OpenAI(timeout=120, max_retries=0)


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def prepare_case(case_id: str, base_row: dict, graph_row: dict) -> tuple[dict, dict, str]:
    case = controls.BY_ID.get(str(case_id))
    if case is None:
        raise ValueError("Case is outside the frozen development manifest")
    history = controls.prepare_history(case)
    turn_by_id = {str(turn["record_id"]): turn for turn in history["turns"]}
    contexts: dict[str, str] = {}
    answers: dict[str, str] = {}
    for method in METHODS:
        if method == "graph_ppr":
            retrieval = graph_row["retrieval"]
            context = graph_row["selected_context"]
            answer = graph_row["answer"]["text"]
        else:
            retrieval = base_row["retrieval"][method]
            selected_ids = retrieval.get("selected_turn_ids", [])
            context = controls.render_context(selected_ids, turn_by_id)
            saved_answer = base_row["answers"][method]
            answer = saved_answer["text"]
            if saved_answer["model"] != "gpt-4o-mini-2024-07-18":
                raise ValueError(f"Generation model differs for {method}")
        recorded_tokens = int(retrieval["selected_context_tokens_o200k"])
        actual_tokens = len(controls.ENC.encode(context))
        if actual_tokens != recorded_tokens:
            raise ValueError(f"Saved context token mismatch for {method}: {actual_tokens} != {recorded_tokens}")
        if method not in UNCAPPED and actual_tokens > 1500:
            raise ValueError(f"Saved context exceeded the 1,500-token cap for {method}")
        contexts[method] = context
        answers[method] = answer

    expected_generator = base_row["answers"]["bm25"]["model"]
    if expected_generator != "gpt-4o-mini-2024-07-18" or graph_row["answer"]["model"] != expected_generator:
        raise ValueError("Generation model differs across saved arms")
    return contexts, answers, str(base_row["question"])


def run_case(case_id: str, base_row: dict, graph_row: dict) -> dict:
    contexts, answers, question = prepare_case(case_id, base_row, graph_row)
    ordered = list(METHODS)
    random.Random(str(case_id) + "|memory-nine-arm-blind-judge-v1").shuffle(ordered)
    label_to_method = {chr(ord("A") + index): method for index, method in enumerate(ordered)}
    payload = {
        "question": question,
        "candidates": {
            label: {"retrieved_history": contexts[method], "answer": answers[method]}
            for label, method in label_to_method.items()
        },
    }
    request_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf8")).hexdigest()
    started = time.perf_counter()
    response = CLIENT.chat.completions.create(
        model=MODEL,
        reasoning_effort="low",
        max_completion_tokens=1800,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    latency = time.perf_counter() - started
    try:
        judgment = json.loads(response.choices[0].message.content or "")
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Judge returned invalid JSON") from exc
    ratings = judgment.get("ratings")
    if not isinstance(ratings, dict) or set(ratings) != set(label_to_method):
        raise ValueError("Judge returned an incomplete nine-arm rating map")
    dimension_scores = {}
    for label in label_to_method:
        value = ratings[label]
        if isinstance(value, list) and len(value) == len(DIMENSIONS):
            scores = value
        elif isinstance(value, dict) and set(value) == set(DIMENSIONS):
            scores = [value[dimension] for dimension in DIMENSIONS]
        else:
            raise ValueError("Each arm must have five dimension scores")
        if any(type(score) is not int or not 1 <= score <= 5 for score in scores):
            raise ValueError("Judge dimension scores must be integers from 1 to 5")
        dimension_scores[label] = scores
    winner_label = judgment.get("winner")
    if winner_label not in {*label_to_method.keys(), "tie"}:
        raise ValueError("Judge returned an invalid winner label")

    usage = response.usage.model_dump() if response.usage else {}
    input_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "case_id": str(case_id),
        "request_sha256": request_hash,
        "blind_label_to_method": label_to_method,
        "method_dimension_scores": {method: dimension_scores[label] for label, method in label_to_method.items()},
        "method_ratings_1_to_5": {method: sum(dimension_scores[label]) / len(DIMENSIONS) for label, method in label_to_method.items()},
        "winner_method": label_to_method.get(winner_label) if winner_label != "tie" else "tie",
        "judge_model_requested": MODEL,
        "judge_model_returned": str(response.model),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_s": latency,
        "estimated_cost_usd": (input_tokens * PRICE[0] + output_tokens * PRICE[1]) / 1_000_000,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_data = json.loads(BASE_PATH.read_text(encoding="utf8"))
    graph_data = json.loads(GRAPH_PATH.read_text(encoding="utf8"))
    base_rows = {row["case_id"]: row for row in base_data.get("results", [])}
    graph_rows = {row["case_id"]: row for row in graph_data.get("results", [])}
    manifest_hash = base_data["protocol"].get("development_manifest_sha256")
    if len(base_rows) != 200 or len(graph_rows) != 200 or set(base_rows) != set(graph_rows):
        raise SystemExit("Expected matching 200-case source artifacts")
    if not manifest_hash or manifest_hash != graph_data["protocol"].get("development_manifest_sha256"):
        raise SystemExit("Source development manifest hashes do not match")
    if base_data["protocol"].get("final_holdout_accessed") is not False or graph_data["protocol"].get("final_holdout_accessed") is not False:
        raise SystemExit("Source artifact does not assert that the final holdout stayed sealed")

    preflight_sizes = []
    for case_id in base_rows:
        contexts, answers, question = prepare_case(case_id, base_rows[case_id], graph_rows[case_id])
        payload = {"question": question, "contexts": contexts, "answers": answers}
        preflight_sizes.append(len(controls.ENC.encode(json.dumps(payload, ensure_ascii=False))))
    preflight = {
        "preflight": "passed",
        "cases": len(base_rows),
        "arms_per_case": len(METHODS),
        "same_generator": base_data["protocol"]["generator"] == graph_data["protocol"]["generator"] == "gpt-4o-mini-2024-07-18",
        "max_serialized_payload_tokens_without_system_prompt": max(preflight_sizes),
        "mean_serialized_payload_tokens_without_system_prompt": round(sum(preflight_sizes) / len(preflight_sizes), 1),
        "final_holdout_accessed": False,
    }
    if "--preflight-only" in sys.argv:
        print(json.dumps(preflight, indent=2))
        return

    completed: dict[str, dict] = {}
    errors: list[dict] = []
    if OUT_PATH.exists():
        previous = json.loads(OUT_PATH.read_text(encoding="utf8"))
        if previous.get("protocol", {}).get("development_manifest_sha256") != manifest_hash:
            raise SystemExit("Existing checkpoint belongs to a different development manifest")
        completed = {row["case_id"]: row for row in previous.get("results", [])}
        errors = list(previous.get("errors", []))

    run_manifest = {
        "status": "in_progress",
        "recovery_of": "v3_memory_nine_arm_blind_judge_b2_200 failed attempt; 22 responses were returned but the first parser expected each five-dimension score to be a single integer",
        "case_count": 200,
        "arm_count": len(METHODS),
        "arms": METHODS,
        "development_manifest_sha256": manifest_hash,
        "final_holdout_accessed": False,
        "judge_model": MODEL,
        "generation_model": base_data["protocol"]["generator"],
        "context_policy": "Native Recent History and GraphMemory v1 remain uncapped; all four budget-matched/retrieval candidates remain capped at 1,500 o200k tokens.",
        "max_serialized_payload_tokens_without_system_prompt": max(preflight_sizes),
        "mean_serialized_payload_tokens_without_system_prompt": sum(preflight_sizes) / len(preflight_sizes),
        "protocol_sha256": digest_file(PROTOCOL_PATH),
        "source_hashes": {
            str(BASE_PATH.relative_to(ROOT)): digest_file(BASE_PATH),
            str(GRAPH_PATH.relative_to(ROOT)): digest_file(GRAPH_PATH),
            str(PROTOCOL_PATH.relative_to(ROOT)): digest_file(PROTOCOL_PATH),
            str(Path(__file__).resolve().relative_to(ROOT)): digest_file(Path(__file__).resolve()),
        },
        "price_usd_per_million_input_output": {"input": PRICE[0], "output": PRICE[1]},
        "raw_content_policy": "Do not persist query, answer, retrieved history, or judge rationale; save only input hashes, method ratings, blinding metadata, and usage.",
    }
    atomic_json(MANIFEST_PATH, run_manifest)

    pending = [case_id for case_id in base_rows if case_id not in completed]

    def persist() -> None:
        ordered_results = [completed[key] for key in base_rows if key in completed]
        atomic_json(OUT_PATH, {"protocol": run_manifest, "results": ordered_results, "errors": errors})
        run_manifest["completed_cases"] = len(completed)
        run_manifest["errors"] = len(errors)
        failed_case_ids = {str(row.get("case_id")) for row in errors}
        run_manifest["recovered_error_cases"] = sorted(failed_case_ids & set(completed))
        run_manifest["incremental_input_tokens"] = sum(row["input_tokens"] for row in completed.values())
        run_manifest["incremental_output_tokens"] = sum(row["output_tokens"] for row in completed.values())
        run_manifest["incremental_cost_estimate_usd"] = sum(row["estimated_cost_usd"] for row in completed.values())
        run_manifest["mean_judge_latency_s"] = sum(row["latency_s"] for row in completed.values()) / max(1, len(completed))
        atomic_json(MANIFEST_PATH, run_manifest)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            pool.submit(run_case, case_id, base_rows[case_id], graph_rows[case_id]): case_id
            for case_id in pending
        }
        for future in concurrent.futures.as_completed(future_map):
            case_id = future_map[future]
            try:
                completed[case_id] = future.result()
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                error_row = {"case_id": case_id, "error_type": type(exc).__name__, "status_code": status_code}
                if isinstance(exc, ValueError):
                    error_row["error_reason"] = str(exc)
                errors.append(error_row)
            with LOCK:
                persist()
            print(f"nine-arm judge {len(completed)}/200; errors={len(errors)}", flush=True)

    failed_case_ids = {str(row.get("case_id")) for row in errors}
    if len(completed) == 200 and not errors:
        run_manifest["status"] = "complete"
    elif len(completed) == 200 and failed_case_ids.issubset(completed):
        run_manifest["status"] = "complete_with_recovered_attempts"
    else:
        run_manifest["status"] = "incomplete"
    persist()
    print(json.dumps(run_manifest, indent=2))


if __name__ == "__main__":
    main()
