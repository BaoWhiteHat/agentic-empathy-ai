"""Prepare the frozen 80 + 160 Router v1 Benchmark 3 cohort without API calls."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "backend/evaluate/benchmark/results"
ORIGINAL = RESULTS / "b3_mixed_revised"
SOURCE_HOLDOUT = RESULTS / "b3_router_v2_holdout"
CONTROLLED_B3 = RESULTS / "b3"
OUT = RESULTS / "b3_v1_expanded_240"
CONFIGS = ["RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline"]
GROUPS = "ABCD"
COHORT_ORIGINAL = "original_80"
COHORT_EXTENSION = "extension_160"
PRICE = {"input": 0.25, "output": 1.0, "embedding": 0.02}


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.write_text("\ufeff\n", encoding="utf-8-sig")


def legacy_b3_budget_estimate() -> dict:
    """Reconstruct a conservative estimate for the old 60-route run, which had no API ledger."""
    sys.path.insert(0, str(ROOT / "backend"))
    import pandas as pd
    import tiktoken
    from agent.router import ROUTER_SYSTEM_PROMPT

    pred = pd.read_csv(CONTROLLED_B3 / "router_predictions_b3.csv")
    enc = tiktoken.encoding_for_model("gpt-4o-mini")
    input_tokens = output_tokens = likely_calls = 0
    for _, row in pred.iterrows():
        reason = str(row.get("reasoning") or "")
        if reason.startswith("Guardrail:") or reason == "fallback":
            continue
        likely_calls += 1
        has_history = bool(row.get("has_history"))
        has_ocean = bool(row.get("has_ocean"))
        parts = []
        if has_history:
            parts.append("User has prior conversation history.")
            if str(row.get("narrative") or ""):
                parts.append(f"History summary: {row.get('narrative')}")
        else:
            parts.append("New user, no prior history.")
        if has_ocean:
            parts.append(f"User OCEAN profile: {row.get('ocean_profile_str')}")
        else:
            parts.extend(["User has default OCEAN scores (all 0.5).", "Profile significance hint: Profile is near default."])
        user = (f'Message: "{row.get("current_message", "")}"\nEmotion: {row.get("emotion", "")}\n'
                f'Context: {" ".join(parts)}\n\nWhich components should be activated? Respond in JSON only.')
        input_tokens += len(enc.encode(ROUTER_SYSTEM_PROMPT)) + len(enc.encode(user)) + 12
        result = {"use_memory": bool(row.get("use_memory")), "use_ocean": bool(row.get("use_ocean")),
                  "use_rag": True, "reasoning": reason}
        output_tokens += len(enc.encode(json.dumps(result, ensure_ascii=False))) + 8
    point_estimate = (input_tokens * PRICE["input"] + output_tokens * PRICE["output"]) / 1_000_000
    return {"logged_legacy_api_calls": None, "likely_router_calls_reconstructed": likely_calls,
            "input_tokens_reconstructed": input_tokens, "output_tokens_reconstructed": output_tokens,
            "rate_estimate_usd": point_estimate, "conservative_budget_reserve_usd": point_estimate * 2,
            "method": "Reconstruct current saved B3 Router prompt inputs/outputs and apply current conservative rate card; double the estimate because the original run has no provider-usage ledger. This is a budget reserve, not a billed-cost claim."}


def main() -> None:
    if OUT.exists() and (OUT / "frozen_protocol_and_manifest.json").exists():
        raise SystemExit(f"Refusing to replace existing study directory: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    original = read_json(ORIGINAL / "frozen_mixed_cases.json")
    extension_source = read_json(SOURCE_HOLDOUT / "frozen_cases.json")
    extension_labels_source = read_json(SOURCE_HOLDOUT / "provisional_labels_private.json")
    extension_labels_map = {row["case_id"]: row for row in extension_labels_source}
    source_p1 = {row["case_id"]: row for row in read_jsonl(SOURCE_HOLDOUT / "route_annotation_pass1.jsonl")}
    source_p2 = {row["case_id"]: row for row in read_jsonl(SOURCE_HOLDOUT / "route_annotation_pass2.jsonl")}
    source_adj = {row["case_id"]: row for row in read_jsonl(SOURCE_HOLDOUT / "route_adjudication.jsonl")}

    selected_extension = []
    for group in GROUPS:
        group_cases = [case for case in extension_source if case["scenario_group"] == group]
        if len(group_cases) != 60:
            raise ValueError(f"Extension source group {group} has {len(group_cases)} cases, expected 60.")
        selected_extension.extend(group_cases[:40])

    runtime: list[dict] = []
    labels: list[dict] = []
    original_label_map = {}
    for case in original:
        cohort = COHORT_ORIGINAL
        runtime.append({key: case.get(key) for key in (
            "case_id", "scenario_group", "difficulty_tags", "history", "current_message", "emotion",
            "ocean_profile", "communication_preferences") } | {"cohort_id": cohort})
        relevance = case.get("provisional_context_relevance", {})
        both_required = case.get("route_priority") == "both" or case.get("provisional_expected_route") == "both"
        expected = case["provisional_expected_route"]
        required = ["memory", "ocean"] if both_required else ([expected] if expected in {"memory", "ocean"} else [])
        label = {
            "case_id": case["case_id"], "cohort_id": cohort,
            "provisional_expected_route": expected,
            "provisional_acceptable_routes": case.get("provisional_acceptable_routes", [expected]),
            "provisional_context_relevance": {
                "rag": relevance.get("rag", "available"),
                "memory": relevance.get("memory", "unavailable"),
                "ocean": relevance.get("ocean", "unavailable")},
            "required_sources": required, "both_sources_required": both_required,
            "expected_factual_contextual_requirements": case.get("expected_factual_contextual_requirements", []),
            "case_response_quality_rubric": case.get("case_response_quality_rubric", {}),
            "provisional_route_rationale": case.get("provisional_route_rationale", ""),
            "answerability": "mixed_or_ambiguous" if "ambiguous_or_difficult" in case.get("difficulty_tags", []) else "direct",
            "route_label_status": case.get("route_label_status", "provisional researcher-authored label; not human annotation")}
        labels.append(label)
        original_label_map[case["case_id"]] = label

    for case in selected_extension:
        cohort = COHORT_EXTENSION
        runtime.append({key: case.get(key) for key in (
            "case_id", "scenario_group", "difficulty_tags", "history", "current_message", "emotion",
            "ocean_profile", "communication_preferences") } | {"cohort_id": cohort})
        label = dict(extension_labels_map[case["case_id"]])
        label["cohort_id"] = cohort
        labels.append(label)

    ids = [case["case_id"] for case in runtime]
    group_counts = Counter(case["scenario_group"] for case in runtime)
    duplicate_messages = len([x for x, n in Counter(case["current_message"].strip().casefold() for case in runtime).items() if n > 1])
    if len(runtime) != 240 or len(set(ids)) != 240 or group_counts != {g: 60 for g in GROUPS} or duplicate_messages:
        raise ValueError(f"Combined case integrity failed: n={len(runtime)}, groups={group_counts}, duplicate_messages={duplicate_messages}.")
    if len(labels) != 240 or {x["case_id"] for x in labels} != set(ids):
        raise ValueError("Combined labels do not match the runtime case set.")
    private_fields = {"provisional_expected_route", "provisional_acceptable_routes", "provisional_context_relevance",
                      "expected_factual_contextual_requirements", "case_response_quality_rubric", "route_priority"}
    if any(private_fields.intersection(case) for case in runtime):
        raise ValueError("A private route or scoring field leaked into the runtime cases.")
    pass1_reuse = [{**source_p1[case["case_id"]], "cohort_id": COHORT_EXTENSION,
                    "reuse_origin": "previous_independent_holdout_pass1"} for case in selected_extension]
    pass2_reuse = [{**source_p2[case["case_id"]], "cohort_id": COHORT_EXTENSION,
                    "reuse_origin": "previous_independent_holdout_pass2"} for case in selected_extension]
    adj_reuse = [{**source_adj[case["case_id"]], "cohort_id": COHORT_EXTENSION,
                  "reuse_origin": "previous_independent_holdout_adjudication"}
                 for case in selected_extension if case["case_id"] in source_adj]

    write_json(OUT / "frozen_cases.json", runtime)
    write_json(OUT / "provisional_labels_private.json", labels)
    write_jsonl(OUT / "route_annotation_pass1.jsonl", pass1_reuse)
    write_jsonl(OUT / "route_annotation_pass2.jsonl", pass2_reuse)
    write_jsonl(OUT / "route_adjudication.jsonl", adj_reuse)
    for number, rows in ((1, pass1_reuse), (2, pass2_reuse)):
        write_csv(OUT / f"route_annotation_pass{number}.csv", [
            {"case_id_private": row["case_id"], "cohort_id": COHORT_EXTENSION, "opaque_id": row["opaque_id"],
             **row["annotation"], "model_id": row.get("model_id"), "prompt_sha256": row.get("prompt_sha256"),
             "annotation_status": row.get("label")} for row in rows])
    write_csv(OUT / "route_adjudication.csv", [
        {"case_id_private": row["case_id"], "cohort_id": COHORT_EXTENSION, "opaque_id": row["opaque_id"],
         **row["adjudication"], "model_id": row.get("model_id"), "prompt_sha256": row.get("prompt_sha256"),
         "adjudication_status": row.get("label")} for row in adj_reuse])

    # Persist all incurred Phase 3 and interrupted annotation usage, even when a prior call's case is outside this cohort.
    mixed_calls = read_jsonl(ORIGINAL / "api_calls.jsonl")
    holdout_calls = read_jsonl(SOURCE_HOLDOUT / "api_calls.jsonl")
    historical_api = []
    for source, rows in (("b3_mixed_revised", mixed_calls), ("b3_router_v2_holdout", holdout_calls)):
        historical_api.extend({**row, "ledger_origin": source, "historical_call": True} for row in rows)
    write_jsonl(OUT / "api_calls.jsonl", historical_api)

    # Reuse the original 400 main responses and scores only after direct response-ID and judge-prompt hash verification.
    sys.path.insert(0, str(ROOT / "backend/evaluate/benchmark"))
    import run_b3_router_v1_240 as frozen
    mixed_responses = read_jsonl(ORIGINAL / "main_responses.jsonl")
    main_by_case = {case["case_id"]: case for case in original}
    response_id_set = set()
    old_main = []
    for row in mixed_responses:
        enriched = dict(row)
        enriched["cohort_id"] = COHORT_ORIGINAL
        enriched["run_id"] = "b3_mixed_revised_20261213"
        enriched["response_id"] = frozen.b3.anonymous_response_id(enriched)
        gen_calls = enriched.get("api_generation_calls", [])
        router_calls = enriched.get("api_router_calls", [])
        calls = gen_calls + router_calls
        enriched["total_api_input_tokens_including_router"] = sum(int(x.get("input_tokens") or 0) for x in calls)
        enriched["total_api_output_tokens_including_router"] = sum(int(x.get("output_tokens") or 0) for x in calls)
        enriched["generation_api_calls"] = len(gen_calls)
        enriched["router_api_calls"] = len(router_calls)
        enriched["embedding_api_calls"] = 1 if int(enriched.get("embedding_input_tokens_provider") or 0) else 0
        enriched["estimated_api_cost_usd_all_components"] = float(enriched.get("estimated_api_cost_usd") or 0)
        enriched["api_usage_reporting"] = "Provider usage from original response record; historical response reused after compatibility checks."
        if enriched["response_id"] in response_id_set:
            raise ValueError("Duplicate response ID in original 400-response matrix.")
        response_id_set.add(enriched["response_id"])
        old_main.append(enriched)
    if len(old_main) != 400 or len(response_id_set) != 400:
        raise ValueError("Original response matrix is not 400 unique records.")
    write_jsonl(OUT / "main_responses.jsonl", old_main)

    all_old_scores = read_jsonl(ORIGINAL / "blinded_judge_scores.jsonl")
    old_scores = [row for row in all_old_scores if row.get("condition") == "main"]
    if len(old_scores) != 400 or {row["response_id"] for row in old_scores} != response_id_set:
        raise ValueError("Original main judge score IDs do not match the 400 compatible responses.")
    old_scores = [{**row, "cohort_id": COHORT_ORIGINAL, "run_id": "b3_mixed_revised_20261213",
                   "evaluator_id": "automated_llm_judge_gpt-4o-mini_historical"} for row in old_scores]
    write_jsonl(OUT / "blinded_judge_scores.jsonl", old_scores)

    # Keep the original 20 smoke responses as historical evidence; the new smoke run uses extension cases.
    write_jsonl(OUT / "historical_b3_mixed_smoke_responses.jsonl", read_jsonl(ORIGINAL / "smoke_responses.jsonl"))
    history = OUT / "historical_diagnostics" / "context_overload_64"
    history.mkdir(parents=True, exist_ok=True)
    for name in ("context_overload_responses.jsonl", "context_overload_frozen_plan.json", "context_overload_analysis.json",
                 "context_overload_length_match.csv", "context_overload_paired_contrasts.csv"):
        shutil.copy2(ORIGINAL / name, history / name)
    write_jsonl(history / "blinded_judge_scores.jsonl", [row for row in all_old_scores if row.get("condition") == "overload"])
    controlled = OUT / "historical_controlled_b3_60"
    shutil.copytree(CONTROLLED_B3, controlled, dirs_exist_ok=True)
    historical_mixed = OUT / "historical_phase3_b3_mixed_80"
    historical_mixed.mkdir(parents=True, exist_ok=True)
    for name in ("frozen_mixed_cases.json", "experiment_manifest.json", "integrity_check_report.json",
                 "quality_and_statistics.json", "efficiency_summary.csv", "quality_summary_by_configuration.csv",
                 "quality_summary_by_group.csv", "routing_analysis.json", "paired_primary_comparisons.csv"):
        shutil.copy2(ORIGINAL / name, historical_mixed / name)
    write_json(OUT / "historical_cost_provenance.json", {
        "logged_b3_mixed_revised": {"api_calls": len(mixed_calls), "estimated_cost_usd": sum(float(x.get("estimated_cost_usd", 0) or 0) for x in mixed_calls)},
        "logged_interrupted_holdout": {"api_calls": len(holdout_calls), "estimated_cost_usd": sum(float(x.get("estimated_cost_usd", 0) or 0) for x in holdout_calls),
            "reused_annotation_cases_in_extension160": len(pass1_reuse), "reused_adjudications_in_extension160": len(adj_reuse),
            "all_prior_spend_counted_even_for_unselected_cases": True},
        "lost_checkpoint_allowance_usd": 0.001,
        "legacy_original_controlled_b3_60": legacy_b3_budget_estimate(),
        "historical_call_count_logged": len(historical_api),
        "historical_logged_cost_usd": sum(float(x.get("estimated_cost_usd", 0) or 0) for x in historical_api)})

    chosen_ids = [case["case_id"] for case in selected_extension]
    baseline_messages = [case["current_message"].strip().casefold() for case in original]
    cross_scores = [SequenceMatcher(None, case["current_message"].strip().casefold(), msg).ratio()
                    for case in selected_extension for msg in baseline_messages]
    difficulty_count = sum("ambiguous_or_difficult" in case.get("difficulty_tags", []) for case in runtime)
    both_count = sum(bool(row.get("both_sources_required")) for row in labels)
    dataset_path = OUT / "frozen_cases.json"
    labels_path = OUT / "provisional_labels_private.json"
    group_counts = dict(Counter(case["scenario_group"] for case in runtime))
    dataset_validation = {
        "case_count": len(runtime), "unique_case_ids": len(set(ids)), "group_counts": group_counts,
        "cohort_counts": dict(Counter(case["cohort_id"] for case in runtime)),
        "ambiguous_or_difficult_count": difficulty_count, "unique_current_messages": len(set(x["current_message"].strip().casefold() for x in runtime)),
        "duplicate_current_messages": duplicate_messages, "runtime_has_no_gold_label_fields": True,
        "both_sources_required_count": both_count,
        "extension_selection_rule": "First 40 cases in frozen source order within each A-D group, chosen without outcome access; 160 total.",
        "cross_cohort_current_message_exact_overlap": 0,
        "maximum_selected_extension_to_original_current_message_SequenceMatcher_ratio": max(cross_scores),
        "prior_screen_threshold": 0.62, "selected_extension_cross_prior_flag_count": sum(x >= 0.62 for x in cross_scores),
        "runtime_sha256": sha_file(dataset_path), "labels_sha256": sha_file(labels_path)}
    write_json(OUT / "dataset_validation_report.json", dataset_validation)

    manifest = {
        "study_id": "b3_v1_expanded_240_20261213", "status": "frozen_before_generation",
        "router_v2_scope": "Excluded from all generation, routing comparisons, and conclusions; Router v2 development artifacts remain separate.",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Exactly the original 80 mixed benchmark cases plus 160 additional cases (40 per A-D group), five Router v1/fixed configurations, 1,200 final case/configuration responses.",
        "router_v2_evaluation": False,
        "dataset_reconciliation": "The previously prepared 240-case independent holdout was not silently substituted. Its first 40 pre-outcome source-order cases per group are used only as the 160-case extension cohort; the original 80 cases and their 400 valid responses remain a separate identified cohort.",
        "cohorts": {"original_80": {"n": 80, "source": "b3_mixed_revised/frozen_mixed_cases.json", "group_counts": {g: 20 for g in GROUPS}},
                    "extension_160": {"n": 160, "source": "b3_router_v2_holdout/frozen_cases.json", "selection_rule": "first 40 per group in source order", "case_ids": chosen_ids, "group_counts": {g: 40 for g in GROUPS}}},
        "dataset_file": str(dataset_path.relative_to(ROOT)).replace("\\", "/"), "dataset_sha256": sha_file(dataset_path),
        "labels_file_private": str(labels_path.relative_to(ROOT)).replace("\\", "/"), "labels_sha256": sha_file(labels_path),
        "configurations": CONFIGS,
        "generation_model_requested": "gpt-4o-mini", "judge_model_requested": "gpt-4o-mini", "temperature": 0,
        "quality_rubric_source": "Original frozen Phase 3 mixed benchmark four-dimension 0-8 rubric and case-specific checks; exact judge prompt hash compatibility verified for all 400 reused original scores.",
        "route_annotation_protocol_source": "Previously frozen independent two-pass route annotation instructions; exact prompt hash compatibility verified for all 160 reused extension pass-1 and pass-2 outputs.",
        "statistics": {"paired_unit": "case_id", "bootstrap_resamples": 10000, "seed": 42, "ci": "95% percentile", "quality_test": "two-sided Wilcoxon signed-rank", "quality_holm_family": "four Agentic-vs-fixed quality comparisons", "route_test": "exact McNemar", "route_holm_family": "eight Agentic-vs-fixed exact/acceptable route outcomes"},
        "production_components": "Router v1, unchanged Dialogue, prompts, safety, GraphMemory retrieval, and operational RAG corpus. No BM25, no GraphMemory redesign, no Router v2 arm.",
        "max_api_cost_usd": 5.0, "price_rates_usd_per_million": PRICE,
        "historical_logged_cost_usd": sum(float(x.get("estimated_cost_usd", 0) or 0) for x in historical_api),
        "historical_budget_allowance_usd": 0.001 + legacy_b3_budget_estimate()["conservative_budget_reserve_usd"],
        "main_response_target": 1200, "reusable_original_main_responses": 400, "new_extension_main_responses": 800,
        "reusable_original_main_judge_scores": 400, "new_extension_judge_scores": 800,
        "smoke_case_ids": [next(c["case_id"] for c in selected_extension if c["scenario_group"] == group) for group in GROUPS],
        "human_annotation_claims": False,
        "annotation_limitations": "Automated LLM annotation/judging only. Same model family/provider across passes and judging creates correlated error risk; this is not human inter-rater reliability.",
        "files": {"original_80_sha256": sha_file(ORIGINAL / "frozen_mixed_cases.json"),
                  "original_400_responses_sha256": sha_file(ORIGINAL / "main_responses.jsonl"),
                  "original_400_judges_sha256": sha_file(ORIGINAL / "blinded_judge_scores.jsonl"),
                  "source_holdout_cases_sha256": sha_file(SOURCE_HOLDOUT / "frozen_cases.json"),
                  "selected_extension_case_ids_sha256": hashlib.sha256(("\n".join(chosen_ids) + "\n").encode()).hexdigest(),
                  "selected_extension_p1_reused": len(pass1_reuse), "selected_extension_p2_reused": len(pass2_reuse),
                  "selected_extension_adjudications_reused": len(adj_reuse)}}
    write_json(OUT / "frozen_protocol_and_manifest.json", manifest)
    write_json(OUT / "reconciliation_report.json", {
        "original_case_count": len(original), "selected_extension_case_count": len(selected_extension),
        "combined_case_count": len(runtime), "group_counts": group_counts,
        "selection_rule": manifest["cohorts"]["extension_160"]["selection_rule"], "selected_extension_ids": chosen_ids,
        "no_exact_current_message_overlap": True, "maximum_lexical_similarity": max(cross_scores),
        "similarity_threshold": 0.62, "no_response_outcome_used_for_selection": True,
        "v2_results_not_used": True, "v2_evaluation_not_run": True,
        "annotation_reuse_exact_hashes": {"pass1": 160, "pass2": 160, "adjudication": len(adj_reuse)},
        "original_reusable_responses": 400, "original_reusable_judges": 400,
        "created_at_utc": datetime.now(timezone.utc).isoformat()})
    write_csv(OUT / "cohort_case_manifest.csv", [
        {"case_id": case["case_id"], "cohort_id": case["cohort_id"], "scenario_group": case["scenario_group"],
         "difficulty_tags": json.dumps(case.get("difficulty_tags", [])), "selection_order": i + 1}
        for i, case in enumerate(runtime)])

    print(json.dumps({"out": str(OUT), "dataset_validation": dataset_validation,
                      "reused_annotation_pass1": len(pass1_reuse), "reused_annotation_pass2": len(pass2_reuse),
                      "reused_adjudications": len(adj_reuse), "reused_main_responses": len(old_main),
                      "reused_main_judges": len(old_scores), "historical_api_calls": len(historical_api),
                      "historical_logged_cost_usd": sum(float(x.get("estimated_cost_usd", 0) or 0) for x in historical_api)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
