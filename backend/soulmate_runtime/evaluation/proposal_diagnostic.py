"""Blinded post-hoc quality check of natural one-step refinement proposals."""
import concurrent.futures
import json
import random
from statistics import mean

from ..experiments.common import BACKEND, DEV, OUT, append, manifest, rows, save, setup_env, sha
from ..experiments.score import B1_RUBRIC, DIMS, contrast, schema, usage_summary
from ..runtime import make_gateway, usage_scope

SOURCE = OUT / "score_based_evaluator_b1_natural_sweep/outcomes.jsonl"
OUT_DIR = OUT / "score_based_evaluator_b1_natural_sweep/proposal_diagnostic"
ARMS = ("single_pass", "dialogue_refined_once")


def prepare():
    setup_env()
    source = {row["case_id"]: row for row in rows(SOURCE)}
    if len(source) != 67:
        raise ValueError("The 67-case natural sweep must be complete")
    dest = OUT_DIR / "candidates.jsonl"
    if dest.exists():
        existing = {row["case_id"] for row in rows(dest)}
        if existing == set(source):
            return
        raise ValueError("Candidate diagnostic checkpoint is incomplete; preserve it")
    manifest(OUT_DIR, "score_based_evaluator_natural_proposal_diagnostic", [
        __file__, SOURCE, DEV / "score_based_evaluator_b1_natural_sweep_amendment_20261215.md",
        BACKEND / "soulmate_runtime/experiments/score.py"], {
        "n": 67, "arms": ARMS, "candidate": "first dialogue-only revision, if produced",
        "development_only": True, "blind_scores_hidden_from_evaluator": True,
    })
    for identity, row in source.items():
        baseline = row["candidate_outputs"][0]
        proposal = row["candidate_outputs"][1] if len(row["candidate_outputs"]) > 1 else baseline
        append(dest, {"case_id": identity, "message": row["message"],
                      "responses": {ARMS[0]: baseline, ARMS[1]: proposal},
                      "proposal_generated": len(row["candidate_outputs"]) > 1})


def judge(workers=3):
    setup_env()
    data = {row["case_id"]: row for row in rows(OUT_DIR / "candidates.jsonl")}
    dest = OUT_DIR / "judging/scores.jsonl"
    manifest(OUT_DIR / "judging", "score_based_natural_proposal_blind_judge", [
        __file__, OUT_DIR / "candidates.jsonl"], {
        "rubric": B1_RUBRIC, "schema": {"A": schema("b1")["properties"]["A"],
                                        "B": schema("b1")["properties"]["B"]},
        "arms": ARMS, "shuffle_seed": "case_id|natural-proposal-v1",
        "hidden_benchmark_labels_or_references": "not supplied",
    })
    saved = {row["case_id"] for row in rows(dest)}
    gateway = make_gateway()
    item_schema = schema("b1")["properties"]["A"]
    response_schema = {"type": "object", "properties": {k: item_schema for k in "AB"},
                       "required": list("AB"), "additionalProperties": False}

    def work(identity, case):
        order = list(ARMS)
        random.Random(identity + "|natural-proposal-v1").shuffle(order)
        payload = {"message": case["message"],
                   "responses": {label: case["responses"][arm] for label, arm in zip("AB", order)}}
        with usage_scope() as usage:
            result = gateway.respond([
                {"role": "system", "content": "Evaluate anonymous responses independently. " + B1_RUBRIC},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ], schema=response_schema, structured=True)
        raw = json.loads(result.output_text)
        return {"case_id": identity,
                "scores": {arm: raw[label] for label, arm in zip("AB", order)}, "usage": usage}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, identity, row) for identity, row in data.items()
                       if identity not in saved]
            for future in concurrent.futures.as_completed(futures):
                result = future.result(); append(dest, result); saved.add(result["case_id"])
    finally:
        gateway.client.close()
    if saved != set(data):
        raise RuntimeError("Proposal blind judging is incomplete")


def analyze():
    data = {row["case_id"]: row for row in rows(OUT_DIR / "candidates.jsonl")}
    judged = {row["case_id"]: row for row in rows(OUT_DIR / "judging/scores.jsonl")}
    if len(data) != 67 or set(data) != set(judged):
        raise ValueError("Proposal diagnostic and blind judging must be complete")
    ids = sorted(data)
    def total(identity, arm):
        return sum(judged[identity]["scores"][arm][dimension] for dimension in DIMS["b1"])
    epitome_path = OUT_DIR / "epitome/analysis.json"
    epitome = json.loads(epitome_path.read_text(encoding="utf8")) if epitome_path.exists() else None
    source_rows = {row["case_id"]: row for row in rows(SOURCE)}
    proposed = sum(row["proposal_generated"] for row in data.values())
    costs = []
    for row in source_rows.values():
        costs.extend(call for group in row["usage_groups"]
                     if group["candidate_index"] <= 1 for call in group["calls"])
    result = {
        "designation": "post-hoc scorer-validation diagnostic; not the selected retry-cap outcomes",
        "n": len(ids), "proposal_generated_n": proposed,
        "luna_judge": {
            "means_0_8": {arm: mean(total(i, arm) for i in ids) for arm in ARMS},
            "paired_dialogue_refinement_vs_single_pass": contrast(
                [total(i, ARMS[1]) for i in ids], [total(i, ARMS[0]) for i in ids]),
        },
        "epitome": epitome,
        "dialogue_eval_and_first_refinement_usage": usage_summary(costs),
        "blind_judge_usage": usage_summary([call for row in judged.values() for call in row["usage"]]),
        "limitations": [
            "The score collapse meant the orchestrator retained baseline outputs; proposed revisions are analyzed separately.",
            "67 previously inspected cases; Luna judge shares the candidate/evaluator family; EPITOME is an automated proxy.",
            "This does not validate the v2 rubric, threshold, stopping rule, or a reactivation strategy.",
        ],
        "source_hashes": {"candidates": sha(OUT_DIR / "candidates.jsonl"),
                          "judging": sha(OUT_DIR / "judging/scores.jsonl")},
    }
    save(OUT_DIR / "analysis.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "judge", "analyze"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    {"prepare": prepare, "judge": lambda: judge(args.workers), "analyze": analyze}[args.action]()
