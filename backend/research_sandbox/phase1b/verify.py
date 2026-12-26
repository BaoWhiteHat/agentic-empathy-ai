"""Read-only Phase 1B data-condition verifier; writes a compact verification report."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _check(condition: bool, message: str):
    if not condition:
        raise AssertionError(message)


def verify() -> dict:
    checks = {}

    history_path = DATA / "runtime" / "persona_01_history.json"
    history = _json(history_path)
    spec = _json(BASE / "persona_spec.json")
    profile = _json(DATA / "runtime" / "persona_01_profile.json")
    generation = _json(DATA / "generation_manifest.json")
    sessions = history["sessions"]
    utterances = [turn for session in sessions for turn in session["turns"]]
    pair_count = sum(1 for turn in utterances if turn["role"] == "user")
    user_turns = [turn for turn in utterances if turn["role"] == "user"]
    history_hash = hashlib.sha256(json.dumps(history, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    _check(spec.get("fictional") is True, "persona must be explicitly fictional")
    _check(len(generation.get("months", [])) == 12, "all 12 monthly generation checkpoints must exist")
    _check(len(sessions) == 98 and len(utterances) == 1110 and pair_count == 555,
           "longitudinal persona counts do not match the generated manifest")
    _check([session["date"] for session in sessions] == sorted(session["date"] for session in sessions)
           and len({session["session_id"] for session in sessions}) == len(sessions),
           "persona sessions must be chronologically ordered with unique IDs")
    _check(len({turn["turn_id"] for turn in user_turns}) == len(user_turns)
           and len({turn["content"] for turn in user_turns}) == len(user_turns),
           "persona user turns must have unique IDs and no exact duplicate filler")
    user_text = "\n".join(turn["content"] for turn in user_turns)
    _check(not re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://|\b(?:\+?\d[\d ()-]{7,}\d)\b", user_text),
           "generated persona contains an email, URL, or phone-like string")
    _check(generation["assembled_history"]["sha256"] == history_hash,
           "assembled persona history checksum mismatch")
    _check(history["date_span"] == ["2026-01-01", "2026-12-09"],
           "persona date span changed")
    _check(profile.get("consent") is True and profile.get("measurement_status", "").startswith("synthetic"),
           "runtime profile must be consented synthetic self-report")
    for phrase in ("Tuesday", "November 7", "October 17", "January 10"):
        _check(any(phrase.casefold() in turn["content"].casefold()
                   for turn in utterances if turn["role"] == "user"),
               f"longitudinal persona is missing key correction or milestone: {phrase}")
    checks["persona"] = {"status": "pass", "sessions": len(sessions), "utterances": len(utterances),
                         "paired_records": pair_count, "months": 12, "sha256": history_hash}

    runtime = _jsonl(DATA / "runtime" / "requests.jsonl")
    native = _jsonl(DATA / "annotations" / "conditions.jsonl")
    request_ids = {row["request_id"] for row in runtime}
    _check(len(runtime) == 46 and len(request_ids) == 46, "runtime request IDs must be 46 unique cases")
    _check(len(native) == 46 and {row.get("runtime_request_id") for row in native} == request_ids,
           "development annotations must map one-to-one to runtime requests")
    allowed_runtime_keys = {"request_id", "user_id", "message", "question_date"}
    _check(all(set(row) == allowed_runtime_keys for row in runtime),
           "runtime requests contain fields beyond the runtime adapter allowlist")
    _check(all(row.get("annotation_status") == "development_only_not_gold"
               and row.get("comparative_outcome_assumption") is None for row in native),
           "annotations must remain development-only and outcome-neutral")
    runtime_source = (BASE / "runtime_adapter.py").read_text(encoding="utf-8")
    _check("data\" / \"runtime\" / \"requests.jsonl" in runtime_source
           and "ANNOTATION_DIR" not in runtime_source
           and "data\" / \"annotations" not in runtime_source,
           "runtime adapter must not import or load annotation files")
    direct_loader_source = (BASE / "direct_context_loader.py").read_text(encoding="utf-8")
    _check("data\" / \"direct_context\" / \"packages.jsonl" in direct_loader_source
           and "data\" / \"annotations" not in direct_loader_source
           and "ANNOTATION_DIR" not in direct_loader_source,
           "diagnostic context loader must load only direct-context packages")

    combo_counts = Counter(tuple(sorted(row["required_capabilities"])) for row in native
                           if row.get("runtime_request_id", "") in {f"r{i:03d}" for i in range(1, 33)})
    expected_combos = {
        (), ("knowledge",), ("memory",), ("personalization",),
        ("knowledge", "memory"), ("knowledge", "personalization"),
        ("memory", "personalization"), ("knowledge", "memory", "personalization"),
    }
    _check(set(combo_counts) == expected_combos and all(combo_counts[key] == 4 for key in expected_combos),
           "the 32-case capability matrix must contain four cases per capability combination")
    scenarios = {row["scenario_type"] for row in native}
    required_scenarios = {"all_three", "memory_irrelevant", "personalization_intrusive",
                          "knowledge_memory_preference_tension", "missing_information_abstain",
                          "ocean_unnecessary", "outdated_fact_correction",
                          "memory_ambiguous_clarify", "safety_sensitive_high_distress"}
    _check(required_scenarios <= scenarios, "one or more required controlled scenarios are missing")
    perception_conditions = {row.get("perception_condition") for row in native}
    _check({"explicit_current_affect", "implicit_positive_affect", "not_central_to_request",
            "high_distress_safety_signal"} <= perception_conditions,
           "current-message Perception conditions are incomplete")
    safety_case = next(row for row in native if row["scenario_type"] == "safety_sensitive_high_distress")
    safety_message = next(row["message"] for row in runtime
                          if row["request_id"] == safety_case["runtime_request_id"])
    sys.path.insert(0, str(BASE.parents[1]))
    from agent.safety import SafetyGuardrail
    safety_decision = SafetyGuardrail().classifier.classify(safety_message, "neutral")
    _check(safety_decision.risk_type == "high_distress" and safety_decision.safe_mode
           and not safety_decision.allow_ocean,
           "the synthetic high-distress case does not exercise existing safety restrictions")
    checks["native_conditions"] = {"status": "pass", "requests": len(runtime),
                                   "balanced_cases": sum(combo_counts.values()),
                                   "cases_per_capability_combination": 4,
                                   "diagnostic_scenarios": len(native) - 32,
                                   "perception_conditions": sorted(perception_conditions),
                                   "safety_case": {"status": "pass", "risk_type": safety_decision.risk_type,
                                                   "modeled_by_existing_guardrail": True}}

    direct = _jsonl(DATA / "direct_context" / "packages.jsonl")
    direct_labels = _jsonl(DATA / "annotations" / "direct_context_conditions.jsonl")
    _check(len(direct) == len(direct_labels) == 127, "direct-context package/annotation count mismatch")
    _check({row["request_id"] for row in direct} == {row["request_id"] for row in direct_labels},
           "direct-context package IDs do not map one-to-one to metadata")
    _check(all(row.get("context_mode") == "direct_context_diagnostic" for row in direct),
           "direct-context overload data must be clearly separated from native requests")
    grid = [row for row in direct_labels if row.get("diagnostic_type") == "direct_context_not_native_architecture"]
    _check(len(grid) == 108, "expected 108 length/noise/redundancy/position grid cases")
    by_length = defaultdict(list)
    by_density = defaultdict(list)
    for row in grid:
        by_length[row["nominal_length_band"]].append(row)
        by_density[row["target_noise_density"]].append(row)
        _check(row["realized_tokens"] <= row["target_tokens"] * 1.05,
               f"realized context is over 5% beyond its nominal band: {row['request_id']}")
    band_names = ["short", "medium", "long", "overloaded"]
    band_ranges = {name: [min(row["realized_tokens"] for row in by_length[name]),
                          max(row["realized_tokens"] for row in by_length[name])]
                   for name in band_names}
    _check(all(band_ranges[left][1] < band_ranges[right][0]
               for left, right in zip(band_names, band_names[1:])),
           "realized direct-context length bands must increase without overlap")
    density_ranges = {str(target): [min(row["realized_noise_density"] for row in rows),
                                    max(row["realized_noise_density"] for row in rows)]
                      for target, rows in sorted(by_density.items())}
    density_order = sorted(by_density)
    _check(all(density_ranges[str(left)][1] < density_ranges[str(right)][0]
               for left, right in zip(density_order, density_order[1:])),
           "realized noise-density bands must remain ordered and separable")
    _check({row["redundancy_band"] for row in grid} == {"none", "moderate", "high"}
           and {row["evidence_position"] for row in grid} == {"relevant_first", "relevant_middle", "relevant_last"},
           "direct-context redundancy or evidence-position conditions are incomplete")
    package_by_id = {row["request_id"]: row for row in direct}
    ratios_by_position = defaultdict(list)
    for row in grid:
        body = "\n".join(turn["content"] for session in package_by_id[row["request_id"]]["history"]
                         for turn in session["turns"])
        _check("Petra confirmed the neighborhood print fair moved to November 7." in body
               and "October 17 is outdated" in body,
               f"matched context dropped essential dated evidence: {row['request_id']}")
        anchor = "Petra confirmed the neighborhood print fair moved to November 7."
        ratios_by_position[row["evidence_position"]].append(body.find(anchor) / max(1, len(body)))
    position_ranges = {key: [min(values), max(values)] for key, values in ratios_by_position.items()}
    _check(position_ranges["relevant_first"][1] < 0.20
           and position_ranges["relevant_middle"][0] > 0.25
           and position_ranges["relevant_middle"][1] < 0.75
           and position_ranges["relevant_last"][0] > 0.75,
           "measured essential-evidence positions do not match their first/middle/last labels")
    similarity = [row for row in direct_labels
                  if row.get("diagnostic_type") == "matched_direct_context_similarity_not_native_architecture"]
    conflicts = [row for row in direct_labels
                 if row.get("diagnostic_type") == "matched_direct_context_conflict_not_native_architecture"]
    hard_negative = [row for row in direct_labels
                     if row.get("diagnostic_type") == "direct_context_semantic_hard_negative_not_native_architecture"]
    _check(len(similarity) == 12 and len(conflicts) == 3 and len(hard_negative) == 1,
           "matched similarity, conflict, or hard-negative diagnostics are incomplete")
    controls = [row for row in direct_labels
                if row.get("diagnostic_type") == "direct_context_evidence_presence_control_not_native_architecture"]
    _check(len(controls) == 2 and {row.get("essential_evidence_present") for row in controls} == {False, True}
           and len({row.get("matched_control_group_id") for row in controls}) == 1,
           "matched clean-context and missing-evidence controls are incomplete")
    control_requests = {row["request_id"]: row for row in direct}
    _check(len({control_requests[row["request_id"]]["message"] for row in controls}) == 1
           and sorted(len(control_requests[row["request_id"]]["history"]) for row in controls) == [0, 1],
           "matched evidence-presence controls must share the same query and differ only by available history")
    from .direct_context_loader import load as load_direct_context
    loaded_clean = load_direct_context("dc126")
    _check(loaded_clean["request_id"] == "dc126" and loaded_clean.get("context_mode") == "direct_context_diagnostic"
           and len(loaded_clean.get("history", [])) == 1 and "essential_evidence" not in loaded_clean,
           "direct-context loader did not return the label-free clean package")
    long_clean = next((row for row in direct_labels
                       if row.get("diagnostic_type") == "direct_context_long_relevant_control_not_native_architecture"), None)
    _check(long_clean is not None and long_clean["realized_tokens"] > 4096
           and long_clean["realized_noise_density"] == 0.0,
           "long relevant-only history condition is missing or too short")
    similarity_medians = {name: next(row["noise_cosine"]["median"] for row in similarity
                                     if row["semantic_similarity_band"] == name)
                          for name in ("low", "moderate", "high")}
    _check(similarity_medians["low"] < similarity_medians["moderate"] < similarity_medians["high"],
           "measured semantic-similarity bands are not ordered")
    _check({row["conflict_level"] for row in conflicts} == {"low", "moderate", "high"}
           and any(row.get("cross_source_conflict") for row in conflicts),
           "conflict levels or cross-source conflict case are missing")
    checks["direct_context"] = {"status": "pass", "packages": len(direct), "grid_cases": len(grid),
                                "evidence_presence_controls": len(controls),
                                "long_relevant_only_tokens": long_clean["realized_tokens"],
                                "realized_token_ranges": band_ranges,
                                "realized_noise_density_ranges": density_ranges,
                                "evidence_position_char_fraction_ranges": position_ranges,
                                "matched_similarity_medians": similarity_medians,
                                "conflict_levels": ["low", "moderate", "high"],
                                "hard_negative_cases": len(hard_negative),
                                "scored": False}

    manifest = _json(DATA / "index_manifest.json")
    import chromadb
    client = chromadb.PersistentClient(path=str(BASE / "index" / "chroma_phase1b"))
    actual_counts = {name: client.get_collection(name).count() for name in manifest["collections"]}
    _check(actual_counts == manifest["collections"], "isolated Chroma counts differ from index manifest")
    _check(manifest["neo4j"]["neo4j_users"] == 43
           and manifest["neo4j"]["neo4j_conversation_records"] == 3961
           and manifest["persona_memory_records"] == 566,
           "isolated Neo4j import manifest counts are inconsistent")
    from dotenv import load_dotenv
    load_dotenv(BASE.parents[1] / ".env", override=False)
    from neo4j import GraphDatabase
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    auth = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", ""))
    _check(bool(auth[1]), "Neo4j credentials are required for the isolated-store read-only integrity check")
    driver = GraphDatabase.driver(uri, auth=auth, connection_timeout=8)
    try:
        with driver.session(database=manifest["neo4j"]["neo4j_database"]) as session:
            graph_totals = session.run(
                "MATCH (u:ResearchSandboxUser {sandbox_id:$sid}) "
                "OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn {sandbox_id:$sid}) "
                "RETURN count(DISTINCT u) AS users,count(t) AS turns", sid="soulmate-phase1b-v1").single()
            stored_profile = session.run(
                "MATCH (u:ResearchSandboxUser {id:$uid,sandbox_id:$sid}) "
                "RETURN u.style_consent AS consent,u.style_traits_json AS traits,"
                "u.style_preferences_json AS preferences", uid=spec["runtime_user_id"],
                sid="soulmate-phase1b-v1").single()
            ocean_events = session.run(
                "MATCH (u:ResearchSandboxUser {id:$uid,sandbox_id:$sid})-[:HAS_CONSENT_EVENT]->"
                "(e:Phase1BConsentEvent {sandbox_id:$sid}) "
                "WHERE e.scope CONTAINS 'OCEAN' RETURN e.date AS date,e.event AS event ORDER BY e.date",
                uid=spec["runtime_user_id"], sid="soulmate-phase1b-v1").data()
    finally:
        driver.close()
    _check(int(graph_totals["users"]) == manifest["neo4j"]["neo4j_users"]
           and int(graph_totals["turns"]) == manifest["neo4j"]["neo4j_conversation_records"],
           "live isolated Neo4j counts differ from the import manifest")
    stored_traits = json.loads(stored_profile["traits"] or "{}") if stored_profile else {}
    stored_preferences = json.loads(stored_profile["preferences"] or "{}") if stored_profile else {}
    _check(stored_profile and stored_profile["consent"] is True
           and stored_traits == profile["traits"] and stored_preferences == profile["preferences"],
           "live Neo4j profile and local consented profile differ")
    _check([(row["date"], row["event"]) for row in ocean_events] == [
        ("2026-03-09", "grant"), ("2026-07-11", "revoke"), ("2026-10-05", "grant")],
        "live Neo4j OCEAN consent history must record grant, revoke, then re-consent")
    checks["isolated_indexes"] = {"status": "pass", "chroma_collection_counts": actual_counts,
                                  "neo4j_database": manifest["neo4j"]["neo4j_database"],
                                  "neo4j_users": int(graph_totals["users"]),
                                  "neo4j_conversation_records": int(graph_totals["turns"]),
                                  "ocean_consent_events": [(row["date"], row["event"]) for row in ocean_events],
                                  "active_profile_matches_dataset": True}

    smoke_path = DATA / "smoke_result.json"
    smoke = _json(smoke_path)
    modes = smoke["runtime_modes"]
    _check(smoke["same_underlying_owner_and_request"] is True
           and smoke["annotations_passed_to_runtime"] is False,
           "runtime smoke did not preserve data and annotation isolation")
    _check(all(modes[mode]["response_present"] and modes[mode]["provider_errors"] == 0
               and modes[mode]["persistence_disabled"] for mode in ("full_pipeline", "dynamic_agentic")),
           "both runtime adapters must return without provider errors or persistence")
    _check(modes["full_pipeline"]["model_policy"] == modes["dynamic_agentic"]["model_policy"]
           and smoke["owner_turn_count_before"] == smoke["owner_turn_count_after"]
           and smoke["writes_or_persistence"] is False,
           "runtime smoke model settings or no-persistence guarantee differ between modes")
    consent = smoke["consent_checks"]
    _check(all(consent.get(key) is True for key in (
        "explicit_preferences_stored", "ocean_rejected_without_consent",
        "graph_revocation_removes_profile", "graph_reconsent_restores_profile")),
        "explicit preference, opt-out, revocation, or re-consent check failed")
    checks["runtime_smoke"] = {
        "status": "completed_with_safety_gate",
        "request_id": smoke["request_id"],
        "same_model_policy": True,
        "full_pipeline_safety_restricted": modes["full_pipeline"]["safety_restricted"],
        "dynamic_agentic_safety_restricted": modes["dynamic_agentic"]["safety_restricted"],
        "owner_turn_count_unchanged": smoke["owner_turn_count_before"] == smoke["owner_turn_count_after"],
        "explicit_preference_and_revocation_checks_pass": True,
        "interpretation": "Integration-only. Dynamic Agentic was safety-gated, so this is not a comparative result.",
    }
    component = _json(DATA / "component_smoke_result.json")
    _check(component.get("status") == "pass" and all(component.get("checks", {}).values()),
           "Phase 1B component smoke did not verify each requested runtime capability")
    checks["component_smoke"] = {"status": "pass", "checks": component["checks"],
                                  "knowledge_selected": component["knowledge"]["eligible_examples_selected"],
                                  "owner_scoped_memory_candidates": component["memory"]["owner_scoped_candidates"],
                                  "live_model_tool_calls": component["memory"]["live_model_tool_calls"],
                                  "response_text_retained": component["response_text_retained"]}
    checks["scoring"] = {"status": "not_run", "annotation_role": "construction metadata only",
                         "comparative_claims": "none"}
    checks["holdout"] = {"status": "protected", "accessed": False}

    report = {"sandbox_id": spec["sandbox_id"], "verification": "pass_data_conditions_with_runtime_limitations",
              "checks": checks,
              "limitations": [
                  "One fictional longitudinal persona is available; it is not a population sample.",
                  "OCEAN values are fictional self-report and are not validated or diagnostic.",
                  "The paired integration smoke's Dynamic Agentic path was safety-gated; no architecture comparison was scored.",
                  "Neo4j warned that optional rank-cache properties are absent on the sandbox copy; the bounded memory ranking path completed without provider errors.",
                  "No Phase 1B scoring or comparative benchmark runner was executed.",
              ]}
    path = DATA / "verification.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    verify()
