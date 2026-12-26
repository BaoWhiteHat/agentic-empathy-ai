"""Apply the preregistered Phase 9B candidate-selection rule once."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]
from backend.evaluate.unified.core import file_hash, write_json
from backend.evaluate.benchmark.development.phase9b_factorial import ARM_IDS
from backend.evaluate.benchmark.development.phase9b_final_campaign import OUT as FINAL_OUT, IDS
from backend.evaluate.benchmark.development.phase9b_context_study import OUT as CONTEXT_OUT

RESULTS = ROOT / "backend/evaluate/benchmark/results/phase9b"
PROTOCOL = ROOT / "docs/revision/phase_9b/05_final_evaluation_preregistered_protocol.md"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def select() -> dict:
    fact_path = RESULTS / "factorial/analysis/factorial_analysis.json"
    native_path = CONTEXT_OUT / "native/analysis.json"
    direct_path = CONTEXT_OUT / "direct/analysis.json"
    factorial, native, direct = (_read(p) for p in (fact_path, native_path, direct_path))
    if any(x.get("status") != "complete" for x in (factorial, native, direct)):
        raise RuntimeError("Candidate selection requires complete factorial and both complete context analyses")
    if any(x.get("missing_score_pairs", 0) or x.get("missing_response_pairs", 0)
           for x in factorial.get("integrity", [])):
        raise RuntimeError("Factorial integrity check failed; candidate selection stopped")

    effects = factorial["factorial_effects"]
    gate = effects["gate"]
    router = effects["router"]
    gate_lower = float(gate["ci95"][0])
    router_lower = float(router["ci95"][0])
    work = factorial["pooled_by_arm"]

    def total_tokens(arm: str) -> float:
        means = work[arm]["mean_work_metrics"]
        return float(means["provider_tokens"] or 0) + float(means["offline_indexing_tokens"] or 0)

    standard_mean = (total_tokens(ARM_IDS[0]) + total_tokens(ARM_IDS[1])) / 2
    gate_mean = (total_tokens(ARM_IDS[2]) + total_tokens(ARM_IDS[3])) / 2
    gate_saving = 1 - gate_mean / standard_mean if standard_mean > 0 else None
    gate_pass = gate_lower > -0.05 and gate_saving is not None and gate_saving >= 0.15

    n_primary = native["primary_architecture_by_interference_effect"]
    d_primary = direct["primary_architecture_by_interference_effect"]
    native_mean = n_primary.get("mean")
    direct_mean = d_primary.get("mean")
    native_support = bool(n_primary.get("supported_by_registered_rule"))
    direct_support = bool(d_primary.get("supported_by_registered_rule"))
    manipulation = direct.get("manipulation_check", {})
    direct_delivery_pass = bool(
        manipulation.get("all_dialogue_inputs_had_matching_injected_context_hash")
        and manipulation.get("long_context_800_token_threshold_passed")
        and manipulation.get("position_context_within_two_percent")
        and manipulation.get("all_long_context_conditions_within_two_percent_of_relevant")
    )
    dynamic_token_reduction = total_tokens(ARM_IDS[3]) < total_tokens(ARM_IDS[2])
    dynamic_pass = bool(
        gate_pass
        and router_lower > -0.05
        and native_mean is not None and float(native_mean) >= 0
        and direct_mean is not None and float(direct_mean) >= 0
        and direct_delivery_pass
        and (native_support or direct_support)
        and dynamic_token_reduction
    )

    chosen = IDS[3] if dynamic_pass else IDS[2]
    record = {
        "status": "frozen_before_final_generation",
        "candidate_configuration": chosen,
        "candidate_gate": "phase9-evidence-sufficiency-v3",
        "mechanism_screen_passed": gate_pass,
        "promotion_eligible": gate_pass,
        "selection_rule": "05_final_evaluation_preregistered_protocol.md; no parameter tuning",
        "decision": {
            "gate_accuracy_lower_95_ci": gate_lower,
            "gate_noninferiority_margin": -0.05,
            "gate_noninferiority_screen_passed": gate_lower > -0.05,
            "gate_mean_total_provider_tokens_vs_standard_arms_saving_fraction": gate_saving,
            "gate_token_saving_threshold": 0.15,
            "gate_token_saving_screen_passed": bool(gate_saving is not None and gate_saving >= 0.15),
            "dynamic_router_accuracy_lower_95_ci": router_lower,
            "dynamic_router_noninferiority_margin": -0.05,
            "dynamic_router_noninferiority_screen_passed": router_lower > -0.05,
            "native_context_primary_mean": native_mean,
            "native_context_primary_supported": native_support,
            "direct_context_primary_mean": direct_mean,
            "direct_context_primary_supported": direct_support,
            "direct_context_manipulation_passed": direct_delivery_pass,
            "dynamic_total_tokens_lower_than_optimized_full": dynamic_token_reduction,
            "dynamic_selection_screen_passed": dynamic_pass,
        },
        "source_sha256": {
            "factorial_analysis": file_hash(fact_path),
            "native_context_analysis": file_hash(native_path),
            "direct_context_analysis": file_hash(direct_path),
            "final_protocol": file_hash(PROTOCOL),
        },
        "fresh_executions_not_independent_validation": True,
        "promotion_note": "Final promotion still requires the preregistered Holm-adjusted quality, resource, cost-estimate, latency, and integrity criteria.",
    }
    FINAL_OUT.mkdir(parents=True, exist_ok=True)
    dest = FINAL_OUT / "candidate_selection.json"
    if dest.exists():
        existing = _read(dest)
        if existing != record:
            raise FileExistsError("Candidate selection is already frozen with a different identity; do not overwrite it")
        return existing
    write_json(dest, record)
    print(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    select()
