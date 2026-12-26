"""Case-level, answer-blind-to-tuning diagnosis of Phase 9 B2 outcomes.

Reads only saved Phase 9 development responses/scores and the frozen B2
development fixture. Output contains case IDs, categories, hashes and numeric
telemetry, never case text or model responses. This is diagnostic only; do not
use the exposed cohort to tune a candidate or claim independent validation.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
P9 = ROOT / "backend/evaluate/benchmark/results/phase9/B2"
CASES = ROOT / "backend/evaluate/benchmark/results/phase5c_unified_development/B2/cases.jsonl"
OUT = ROOT / "backend/evaluate/benchmark/results/phase9b/diagnostics"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(xs):
    values = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return sum(values) / len(values) if values else None


def score_rows(run: Path) -> dict[tuple[str, str], dict]:
    candidates = []
    for path in (run / "scores").glob("*.json"):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if (rows and "official_prompt_accuracy" in rows[0].get("result", {})
                and rows[0].get("scoring_identity", {}).get("version") == "longmemeval-official-prompt-1"):
            candidates.append(rows)
    if len(candidates) != 1:
        raise ValueError(f"Expected one primary B2 score file in {run}, found {len(candidates)}")
    return {(row["case_id"], row["configuration"]): row["result"] for row in candidates[0]}


def load_rep(rep: str, categories: dict[str, str]) -> dict[str, dict]:
    run = P9 / rep / "run"
    scores = score_rows(run)
    result = defaultdict(dict)
    for path in sorted((run / "responses").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        case_id, arm = row["case_id"], row["configuration"]
        score = scores.get((case_id, arm))
        if score is None:
            raise ValueError(f"Missing primary score for {rep}/{case_id}/{arm}")
        trace = row.get("trace", {})
        route = trace.get("route", {})
        ops = route.get("operational_metrics", {})
        rank = ops.get("memory_ranking", {}) or {}
        recall = score.get("eligible_evidence_recall")
        result[case_id][arm] = {
            "correct": bool(score.get("official_prompt_accuracy")),
            "evidence_recall": recall,
            "evidence_recall_available": recall is not None,
            "safety_restricted": bool(trace.get("safety_restricted")),
            "use_memory": bool(route.get("use_memory")),
            "prompt_hashes": [x.get("messages_sha256") for x in trace.get("dialogue_prompt_hashes", [])],
            "retrieved_session_ids": sorted(trace.get("retrieved_session_ids", [])),
            "selected_memory_tokens": int(row.get("context_usage", {}).get("selected_memory_tokens", 0) or 0),
            "injected_context_tokens": int(row.get("context_usage", {}).get("injected_context_tokens", 0) or 0),
            "runtime_provider_tokens": sum(int(row.get("usage", {}).get(k, 0) or 0)
                                            for k in ("input_tokens", "output_tokens", "embedding_tokens")),
            "gate_status": rank.get("status"),
            "gate_action": ("fast_path" if rank.get("skip_listwise") else
                            "escalated" if rank.get("ranker_escalated") else
                            "not_invoked" if rank.get("status") in ("consent_local_fallback", "local_fallback") else "not_applicable"),
            "gate_escalated": rank.get("ranker_escalated"),
            "gate_signals": {key: (rank.get("signals") or {}).get(key) for key in (
                "candidate_count", "semantic_candidate_count", "query_term_coverage",
                "top_semantic_similarity", "evidence_time_span_seconds", "local_selected_count")},
            "gate_checks": rank.get("checks", {}),
            "gate_reason": rank.get("escalation_reason"),
        }
    expected = {(case_id, arm) for case_id in categories for arm in ("p9_optimized_full", "p9_optimized_dynamic")}
    observed = {(case_id, arm) for case_id, arms in result.items() for arm in arms}
    if expected != observed:
        raise ValueError(f"Response/score pair mismatch in {rep}: expected={len(expected)}, observed={len(observed)}")
    return {case_id: dict(arms) for case_id, arms in result.items()}


def public_signal_row(case_id: str, category: str, reps: list[dict]) -> dict:
    c_rows = [rep[case_id]["p9_optimized_full"] for rep in reps]
    d_rows = [rep[case_id]["p9_optimized_dynamic"] for rep in reps]
    c_ok = sum(row["correct"] for row in c_rows)
    d_ok = sum(row["correct"] for row in d_rows)
    actions = Counter(row["gate_action"] for row in d_rows)
    gate_rows = [row for row in d_rows if row["gate_action"] in ("fast_path", "escalated")]
    paired = Counter()
    for c, d in zip(c_rows, d_rows):
        if c["correct"] and d["correct"]:
            paired["both_correct"] += 1
        elif c["correct"]:
            paired["C_only_correct"] += 1
        elif d["correct"]:
            paired["D_only_correct"] += 1
        else:
            paired["both_incorrect"] += 1
    return {
        "case_id": case_id,
        "category": category,
        "repetitions": len(reps),
        "C_correct_repetitions": c_ok,
        "D_correct_repetitions": d_ok,
        "C_mean_eligible_evidence_recall": mean(row["evidence_recall"] for row in c_rows),
        "D_mean_eligible_evidence_recall": mean(row["evidence_recall"] for row in d_rows),
        "D_gate_actions": dict(actions),
        "D_gate_action_stable": len(actions) == 1,
        "D_fastpath_incorrect_repetitions": sum(not row["correct"] for row in d_rows if row["gate_action"] == "fast_path"),
        "D_escalated_incorrect_repetitions": sum(not row["correct"] for row in d_rows if row["gate_action"] == "escalated"),
        "C_dialogue_prompt_hashes": [row["prompt_hashes"] for row in c_rows],
        "D_dialogue_prompt_hashes": [row["prompt_hashes"] for row in d_rows],
        "C_retrieved_session_ids": [row["retrieved_session_ids"] for row in c_rows],
        "D_retrieved_session_ids": [row["retrieved_session_ids"] for row in d_rows],
        "D_fastpath_signal_means": {
            key: mean((row["gate_signals"] or {}).get(key) for row in gate_rows if row["gate_action"] == "fast_path")
            for key in ("candidate_count", "semantic_candidate_count", "query_term_coverage",
                        "top_semantic_similarity", "evidence_time_span_seconds", "local_selected_count")
        },
        "paired_response_patterns": dict(paired),
    }


def main() -> None:
    cases = read_jsonl(CASES)
    categories = {row["case_id"]: row["category"] for row in cases}
    if len(categories) != 72:
        raise ValueError(f"Expected the frozen 72-case B2 development fixture, found {len(categories)}")
    reps = [load_rep(f"p9_rep{i}_20261218", categories) for i in (1, 2, 3)]
    by_group = defaultdict(list)
    case_rows = []
    for case_id in sorted(categories):
        row = public_signal_row(case_id, categories[case_id], reps)
        case_rows.append(row)
        for rep_index, rep in enumerate(reps):
            c = rep[case_id]["p9_optimized_full"]
            d = rep[case_id]["p9_optimized_dynamic"]
            action = d["gate_action"]
            key = (categories[case_id], action)
            by_group[key].append((case_id, c, d))

    groups = {}
    for (category, action), pairs in sorted(by_group.items()):
        c_rows = [pair[1] for pair in pairs]
        d_rows = [pair[2] for pair in pairs]
        groups[f"{category}|{action}"] = {
            "case_repetitions": len(pairs),
            "unique_cases": len({pair[0] for pair in pairs}),
            "C_accuracy": mean(int(row["correct"]) for row in c_rows),
            "D_accuracy": mean(int(row["correct"]) for row in d_rows),
            "C_mean_eligible_evidence_recall": mean(row["evidence_recall"] for row in c_rows),
            "D_mean_eligible_evidence_recall": mean(row["evidence_recall"] for row in d_rows),
            "C_only_correct": sum(c["correct"] and not d["correct"] for _case_id, c, d in pairs),
            "D_only_correct": sum(d["correct"] and not c["correct"] for _case_id, c, d in pairs),
        }

    case_patterns = defaultdict(list)
    for row in case_rows:
        key = (row["category"], row["C_correct_repetitions"], row["D_correct_repetitions"])
        case_patterns["|".join(map(str, key))].append(row["case_id"])

    output = {
        "experiment": "P9B-DIAG-P9-B2-001",
        "status": "complete_diagnostic_only",
        "data_scope": "exposed Phase 9 B2 development cases; no holdout or protected data",
        "warning": "Exploratory diagnosis only. Do not use these outcomes to tune V3 or claim independent validation.",
        "n_cases": len(case_rows),
        "n_case_repetitions": len(case_rows) * len(reps),
        "paired_case_accuracy_patterns_by_category": dict(case_patterns),
        "gate_action_conditioned_groups": groups,
        "case_signals": case_rows,
        "limitations": [
            "D gate actions are selection-conditioned, not randomized; action-stratified differences are not causal.",
            "Evidence-session recall is not exact answer-bearing-record sufficiency, answer generation quality, or stable evidence identity.",
            "Temporary database record IDs are omitted; session IDs and prompt hashes are retained as diagnostics.",
            "The analysis cannot uniquely attribute an error to retrieval, selection, prompt assembly, generation, judge, or stochasticity without controlled ablations.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "p9_b2_failure_diagnosis.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    lines = [
        "# Phase 9 B2 case-level failure diagnosis", "",
        "This is diagnostic-only analysis of the already exposed Phase 9 B2 development cohort. It contains no raw case text or response text. It is not independent validation and must not be used to tune V3.", "",
        "## Case-level correctness consistency", "",
        "Counts below are cases grouped by benchmark category and the number of repetitions in which C/D were correct.", "",
        "| Category | C correct reps | D correct reps | Cases |", "|---|---:|---:|---:|",
    ]
    for key, ids in sorted(output["paired_case_accuracy_patterns_by_category"].items()):
        category, c_n, d_n = key.split("|")
        lines.append(f"| {category} | {c_n}/3 | {d_n}/3 | {len(ids)} |")
    lines += ["", "## Gate-action conditioned association", "",
              "| Category × recorded D action | Repeated observations | Cases | C accuracy | D accuracy | C evidence recall | D evidence recall | C-only / D-only |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, value in groups.items():
        lines.append(f"| {key} | {value['case_repetitions']} | {value['unique_cases']} | {value['C_accuracy']:.3f} | {value['D_accuracy']:.3f} | {value['C_mean_eligible_evidence_recall']:.3f} | {value['D_mean_eligible_evidence_recall']:.3f} | {value['C_only_correct']} / {value['D_only_correct']} |")
    lines += ["", "Gate action is not randomized and repeated rows share cases. Evidence recall is not a direct measure of whether the selected context contained every answer-bearing fact. These strata are descriptive; use the pre-registered 2×2 to estimate Router and Gate effects.", "",
              "Machine-readable case diagnostics (case IDs, category, hashes, and numeric trace signals only): [`p9_b2_failure_diagnosis.json`](p9_b2_failure_diagnosis.json)."]
    (OUT / "p9_b2_failure_diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "cases": output["n_cases"],
                      "groups": groups, "artifacts": [str(OUT / "p9_b2_failure_diagnosis.json"),
                                                        str(OUT / "p9_b2_failure_diagnosis.md")]}, indent=2))


if __name__ == "__main__":
    main()
