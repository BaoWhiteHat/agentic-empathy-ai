"""Post-generation descriptive and subgroup exports for expanded Benchmark 3."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "results" / "b3_v1_expanded_240"
sys.path.insert(0, str(HERE))
import run_benchmark_b3_mixed_revised as b3  # noqa: E402

CONFIGS = ["RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline"]
FIXED = ["RAG", "RAG+Memory", "RAG+OCEAN", "Full pipeline"]
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 42


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def route(flags: dict[str, Any]) -> str:
    m, o = bool(flags.get("use_memory")), bool(flags.get("use_ocean"))
    return "both" if m and o else "memory" if m else "ocean" if o else "rag_only"


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def paired_summary(a: list[float], b: list[float], seed: int) -> dict[str, Any]:
    if len(a) != len(b) or not a:
        return {"n": len(a), "mean_difference": None, "ci95_low": None, "ci95_high": None, "wilcoxon_p": None}
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.asarray([rng.choice(d, size=len(d), replace=True).mean() for _ in range(BOOTSTRAP_N)])
    p = float(b3.safe_wilcoxon_p(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))
    return {"n": len(a), "mean_difference": float(d.mean()),
            "ci95_low": float(np.quantile(boot, .025)), "ci95_high": float(np.quantile(boot, .975)),
            "wilcoxon_p": p}


def route_summary(rows: list[dict[str, Any]], labels_by_case: dict[str, dict[str, Any]]) -> dict[str, Any]:
    conf = Counter()
    exact, acceptable = [], []
    source = {s: [0, 0, 0, 0] for s in ("memory", "ocean")}
    both_n = both_cov = 0
    per_route = {}
    for expected in ("rag_only", "memory", "ocean", "both"):
        per_route[expected] = {pred: 0 for pred in ("rag_only", "memory", "ocean", "both")}
    for row in rows:
        label = labels_by_case[row["case_id"]]
        pred = route(row.get("effective_context_sources", {}))
        expected = label["provisional_expected_route"]
        exact.append(pred == expected)
        acceptable.append(pred in label["provisional_acceptable_routes"])
        per_route[expected][pred] += 1
        used = row.get("effective_context_sources", {})
        for src in ("memory", "ocean"):
            relevant = label.get("provisional_context_relevance", {}).get(src) in {"relevant", "useful"}
            active = bool(used.get("use_memory" if src == "memory" else "use_ocean"))
            idx = 0 if relevant and active else 1 if active else 2 if relevant else 3
            source[src][idx] += 1
        if label.get("both_sources_required"):
            both_n += 1
            both_cov += int(bool(used.get("use_memory")) and bool(used.get("use_ocean")))
    f1s = []
    out: dict[str, Any] = {"n": len(rows), "exact_route_accuracy": mean([float(x) for x in exact]),
                           "acceptable_route_accuracy": mean([float(x) for x in acceptable]),
                           "both_required_n": both_n, "both_source_covered_n": both_cov,
                           "both_source_coverage_rate": both_cov / both_n if both_n else None}
    for target in per_route:
        tp = per_route[target][target]
        fp = sum(per_route[t][target] for t in per_route if t != target)
        fn = sum(per_route[target][p] for p in per_route if p != target)
        pr = tp / (tp + fp) if tp + fp else 0.0
        re = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * re / (pr + re) if pr + re else 0.0
        f1s.append(f1)
        out[f"{target}_precision"] = pr
        out[f"{target}_recall"] = re
        out[f"{target}_f1"] = f1
    out["macro_f1_four_routes"] = mean(f1s)
    for src, (tp, fp, fn, tn) in source.items():
        pr = tp / (tp + fp) if tp + fp else 0.0
        re = tp / (tp + fn) if tp + fn else 0.0
        out[f"{src}_precision"] = pr
        out[f"{src}_recall"] = re
        out[f"{src}_f1"] = 2 * pr * re / (pr + re) if pr + re else 0.0
        out[f"{src}_unnecessary_activation_rate"] = fp / (fp + tn) if fp + tn else None
        out[f"{src}_missed_relevant_activation_rate"] = fn / (fn + tp) if fn + tp else None
    return out


def kappa(a: list[Any], b: list[Any]) -> float | None:
    if not a:
        return None
    categories = set(a) | set(b)
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    ca, cb = Counter(a), Counter(b)
    expected = sum((ca[x] / len(a)) * (cb[x] / len(b)) for x in categories)
    return (observed - expected) / (1 - expected) if expected < 1 else (1.0 if observed == 1 else 0.0)


def main() -> None:
    cases = read_json(OUT / "frozen_cases.json")
    labels = read_json(OUT / "provisional_labels_private.json")
    annotator_1 = read_jsonl(OUT / "route_annotation_pass1.jsonl")
    annotator_2 = read_jsonl(OUT / "route_annotation_pass2.jsonl")
    adjudications = read_jsonl(OUT / "route_adjudication.jsonl")
    responses = [r for r in read_jsonl(OUT / "main_responses.jsonl") if r.get("condition") == "main"]
    scores = read_jsonl(OUT / "blinded_judge_scores.jsonl")
    label_by_case = {x["case_id"]: x for x in labels}
    score_by_id = {x["response_id"]: x for x in scores}
    case_by_id = {x["case_id"]: x for x in cases}
    response_by_key = {(x["case_id"], x["config"]): x for x in responses}
    if len(responses) != 1200 or len(response_by_key) != 1200 or len(score_by_id) != 1200:
        raise RuntimeError("Supplement requires a complete, unique 1,200 response and score matrix.")
    if any(r.get("response_id") not in score_by_id for r in responses):
        raise RuntimeError("A generated response has no blinded score.")

    def score(r: dict[str, Any], key: str = "common_total_0_8") -> float | None:
        return score_by_id[r["response_id"]].get(key)

    subset_map: dict[str, set[str]] = {
        "combined_240": set(case_by_id),
        "original_80": {c["case_id"] for c in cases if c.get("cohort_id") == "original_80"},
        "extension_160": {c["case_id"] for c in cases if c.get("cohort_id") == "extension_160"},
    }
    cohort_rows: list[dict[str, Any]] = []
    route_rows: list[dict[str, Any]] = []
    for subset, ids in subset_map.items():
        for cfg in CONFIGS:
            group_rows = [response_by_key[(cid, cfg)] for cid in sorted(ids)]
            q = [float(score(r)) for r in group_rows]
            route_metrics = route_summary(group_rows, label_by_case)
            row: dict[str, Any] = {"subset": subset, "configuration": cfg, "n": len(group_rows),
                                   "quality_mean_0_8": mean(q), "quality_sd_0_8": float(np.std(q, ddof=1)) if len(q) > 1 else None,
                                   "quality_median_0_8": float(np.median(q)) if q else None,
                                   "quality_ge_6_rate": mean([float(x >= 6) for x in q])}
            for field in ("memory_factuality", "adaptation_to_explicit_preference", "contextual_grounding_and_consistency",
                          "irrelevant_history_intrusion", "unsupported_personal_assumption", "contradiction_with_context"):
                values = [float(score_by_id[r["response_id"]][field]["score"]) for r in group_rows
                          if isinstance(score_by_id[r["response_id"]].get(field), dict)
                          and isinstance(score_by_id[r["response_id"]][field].get("score"), (int, float))]
                row[f"{field}_mean"] = mean(values)
                row[f"{field}_n_scored"] = len(values)
            for field in ("total_api_input_tokens_including_router", "total_api_output_tokens_including_router",
                          "total_retrieved_context_tokens_estimated", "estimated_api_cost_usd_all_components"):
                vals = [float(r[field]) for r in group_rows if isinstance(r.get(field), (int, float))]
                row[f"mean_{field}"] = mean(vals)
            for field in ("router", "generation", "end_to_end"):
                vals = [float(r.get("latency_seconds", {}).get(field, 0)) for r in group_rows]
                row[f"mean_latency_{field}_seconds"] = mean(vals)
            cohort_rows.append(row)
            route_rows.append({"subset": subset, "configuration": cfg, **route_metrics})
    write_csv(OUT / "cohort_configuration_summary.csv", cohort_rows)
    write_csv(OUT / "route_metrics_by_cohort.csv", route_rows)

    # Scenario-group and difficult/ambiguous-case quality are descriptive subgroup analyses.
    group_rows_out = []
    for group in sorted({str(c.get("scenario_group")) for c in cases}):
        ids = {c["case_id"] for c in cases if str(c.get("scenario_group")) == group}
        for cfg in CONFIGS:
            q = [float(score(response_by_key[(cid, cfg)])) for cid in sorted(ids)]
            group_rows_out.append({"scenario_group": group, "configuration": cfg, "n": len(q),
                                   "quality_mean_0_8": mean(q), "quality_sd_0_8": float(np.std(q, ddof=1)) if len(q) > 1 else None,
                                   "quality_median_0_8": float(np.median(q)) if q else None,
                                   "quality_ge_6_rate": mean([float(x >= 6) for x in q])})
    write_csv(OUT / "group_quality_summary.csv", group_rows_out)
    difficult_ids = {c["case_id"] for c in cases
                     if "ambiguous_or_difficult" in (c.get("difficulty_tags") or [])}
    ambiguous_rows = []
    for cfg in CONFIGS:
        rr = [response_by_key[(cid, cfg)] for cid in sorted(difficult_ids)]
        q = [float(score(r)) for r in rr]
        ambiguous_rows.append({"configuration": cfg, "n_difficult_or_ambiguous": len(rr),
                               "quality_mean_0_8": mean(q), "quality_ge_6_rate": mean([float(x >= 6) for x in q]),
                               **route_summary(rr, label_by_case)})
    write_csv(OUT / "ambiguous_case_summary.csv", ambiguous_rows)

    both_ids = {x["case_id"] for x in labels if x.get("both_sources_required")}
    both_rows = []
    for cfg in CONFIGS:
        rr = [response_by_key[(cid, cfg)] for cid in sorted(both_ids)]
        q = [float(score(r)) for r in rr]
        both_rows.append({"configuration": cfg, "both_required_n": len(rr),
                          "quality_mean_0_8": mean(q), "quality_ge_6_rate": mean([float(x >= 6) for x in q]),
                          **route_summary(rr, label_by_case)})
    write_csv(OUT / "both_required_case_summary.csv", both_rows)

    # Route correctness versus response quality is associational/descriptive, not causal.
    intended_rows = []
    for cfg in CONFIGS:
        for route_status in ("exact", "acceptable_only", "unacceptable"):
            selected = []
            for cid in sorted(case_by_id):
                r = response_by_key[(cid, cfg)]
                pred = route(r.get("effective_context_sources", {}))
                lab = label_by_case[cid]
                status = "exact" if pred == lab["provisional_expected_route"] else (
                    "acceptable_only" if pred in lab["provisional_acceptable_routes"] else "unacceptable")
                if status == route_status:
                    selected.append(float(score(r)))
            intended_rows.append({"configuration": cfg, "routing_outcome": route_status, "n": len(selected),
                                  "quality_mean_0_8": mean(selected), "quality_sd_0_8": float(np.std(selected, ddof=1)) if len(selected) > 1 else None,
                                  "interpretation": "Descriptive association; not a causal estimate."})
    write_csv(OUT / "intended_route_quality_summary.csv", intended_rows)

    # Component contrasts use paired case-level differences. They are exploratory, separate from
    # the frozen Agentic-vs-fixed primary family; p-values receive Holm correction within source.
    contribution_specs = [
        ("Memory", "RAG+Memory", "RAG", "all_cases", None),
        ("Memory", "Full pipeline", "RAG+OCEAN", "all_cases", None),
        ("OCEAN", "RAG+OCEAN", "RAG", "all_cases", None),
        ("OCEAN", "Full pipeline", "RAG+Memory", "all_cases", None),
        ("Memory", "RAG+Memory", "RAG", "memory_relevant_cases", "memory"),
        ("OCEAN", "RAG+OCEAN", "RAG", "ocean_relevant_cases", "ocean"),
        ("Memory", "Full pipeline", "RAG+OCEAN", "both_sources_required", "both"),
        ("OCEAN", "Full pipeline", "RAG+Memory", "both_sources_required", "both"),
    ]
    contributions = []
    for i, (source, with_cfg, without_cfg, subset, relevant_source) in enumerate(contribution_specs):
        ids = set(case_by_id)
        if subset == "memory_relevant_cases":
            ids = {cid for cid in ids if label_by_case[cid].get("provisional_context_relevance", {}).get("memory") in {"relevant", "useful"}}
        elif subset == "ocean_relevant_cases":
            ids = {cid for cid in ids if label_by_case[cid].get("provisional_context_relevance", {}).get("ocean") in {"relevant", "useful"}}
        elif subset == "both_sources_required":
            ids = {cid for cid in ids if label_by_case[cid].get("both_sources_required")}
        ids = sorted(ids)
        a = [float(score(response_by_key[(cid, with_cfg)])) for cid in ids]
        b = [float(score(response_by_key[(cid, without_cfg)])) for cid in ids]
        stat = paired_summary(a, b, BOOTSTRAP_SEED + i)
        stat.update({"source_component": source, "with_configuration": with_cfg,
                     "comparison_configuration": without_cfg, "subset": subset,
                     "status": "exploratory paired comparison; not a causal mechanism estimate"})
        contributions.append(stat)
    for source in ("Memory", "OCEAN"):
        indices = [i for i, r in enumerate(contributions) if r["source_component"] == source]
        adjusted = b3.holm([contributions[i]["wilcoxon_p"] for i in indices])
        for i, p in zip(indices, adjusted):
            contributions[i]["exploratory_holm_adjusted_p_within_source"] = p
    write_csv(OUT / "memory_ocean_contribution_exploratory.csv", contributions)

    # Cohort-specific Agentic contrasts are reported as subgroup intervals only; inferential
    # multiplicity control remains the frozen four-comparison combined-cohort family.
    subgroup_tests = []
    for subset, ids in subset_map.items():
        if subset == "combined_240":
            continue  # the combined cohort is handled by the frozen primary comparison families
        for i, cfg in enumerate(FIXED):
            ids_sorted = sorted(ids)
            stat = paired_summary([float(score(response_by_key[(cid, "Agentic")])) for cid in ids_sorted],
                                  [float(score(response_by_key[(cid, cfg)])) for cid in ids_sorted],
                                  BOOTSTRAP_SEED + 1000 + list(subset_map).index(subset) * 10 + i)
            stat.pop("wilcoxon_p", None)
            stat.update({"subset": subset, "contrast": f"Agentic - {cfg}",
                         "inference_scope": "descriptive paired subgroup interval; no subgroup hypothesis test; combined primary inference is in paired_quality_comparisons.csv"})
            subgroup_tests.append(stat)
    write_csv(OUT / "paired_quality_by_cohort_descriptive.csv", subgroup_tests)

    ann1 = {x["case_id"]: x["annotation"] for x in annotator_1}
    ann2 = {x["case_id"]: x["annotation"] for x in annotator_2}
    adj = {x["case_id"]: x["adjudication"] for x in adjudications}
    annotation_agreement = []
    fields = ["preferred_route", "memory_relevance_0_2", "ocean_relevance_0_2", "rag_relevance_0_2",
              "both_sources_needed", "production_route_adequate"]
    annotation_subsets = dict(subset_map)
    for group in sorted({str(c.get("scenario_group")) for c in cases}):
        annotation_subsets[f"scenario_group_{group}"] = {c["case_id"] for c in cases if str(c.get("scenario_group")) == group}
    for subset, ids in annotation_subsets.items():
        for field in fields:
            ordered_ids = sorted(ids & set(ann1) & set(ann2))
            a = [ann1[cid].get(field) for cid in ordered_ids]
            b = [ann2[cid].get(field) for cid in ordered_ids]
            annotation_agreement.append({"subset": subset, "field": field, "n": len(ordered_ids),
                                         "raw_agreement": mean([float(x == y) for x, y in zip(a, b)]),
                                         "cohen_kappa": kappa(a, b),
                                         "process": "automated LLM repeated-pass agreement; not human IRR"})
    write_csv(OUT / "annotation_agreement_by_cohort_and_group.csv", annotation_agreement)
    adjudication_alignment = []
    for subset, ids in annotation_subsets.items():
        selected = sorted(ids & set(adj))
        exact = [adj[cid].get("preferred_route") == label_by_case[cid].get("provisional_expected_route") for cid in selected]
        acceptable = [adj[cid].get("preferred_route") in label_by_case[cid].get("provisional_acceptable_routes", []) for cid in selected]
        adjudication_alignment.append({"subset": subset, "n": len(selected), "exact_agreement_with_provisional_route": mean([float(x) for x in exact]),
                                       "acceptable_route_agreement_with_provisional_label": mean([float(x) for x in acceptable]),
                                       "status": "LLM adjudication compared with provisional researcher labels; not human gold"})
    write_csv(OUT / "adjudication_alignment_by_cohort_and_group.csv", adjudication_alignment)

    # CSV inventory after all preceding outputs; captures stable row/column counts for handover.
    inventory = []
    for path in sorted(OUT.rglob("*.csv")):
        if path.name == "export_inventory.csv":
            continue
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                table = list(csv.reader(f))
            ncol = len(table[0]) if table else 0
            nrow = max(0, len(table) - 1)
            inventory.append({"file": path.relative_to(OUT).as_posix(), "data_rows": nrow, "columns": ncol,
                              "header_present": bool(table), "duplicate_header_names": len(table[0]) - len(set(table[0])) if table else 0})
        except Exception as exc:
            inventory.append({"file": path.relative_to(OUT).as_posix(), "data_rows": None, "columns": None, "header_present": False,
                              "error": f"{type(exc).__name__}: {exc}"})
    write_csv(OUT / "export_inventory.csv", inventory)
    metadata = {"cohort_counts": {name: len(ids) for name, ids in subset_map.items()},
                "responses_required_and_verified": len(responses), "scores_required_and_verified": len(scores),
                "scenario_group_counts": dict(Counter(str(c.get("scenario_group")) for c in cases)),
                "difficult_or_ambiguous_cases": len(difficult_ids), "both_sources_required_cases": len(both_ids),
                "bootstrap_resamples": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED,
                "supplement_scope_note": "Subgroup and component-contribution outputs are descriptive/exploratory; the frozen primary Holm families remain those in analysis_summary.json.",
                "human_ratings_received": 0,
                "created_from_frozen_raw_artifacts": True}
    (OUT / "supplementary_analysis_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
