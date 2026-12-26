"""Failure-tolerant continuation for an existing Phase 5C frozen run.

The official Unified Engine collector remains untouched. This wrapper preserves
its manifest/signature, case/config order, response schema and accounting while
continuing after a failed pair so that the failure remains missing in scoring.
"""
from __future__ import annotations

import copy
import json
import random
import time
import uuid
from pathlib import Path

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.unified import VERSION
from backend.evaluate.unified.core import digest, read_jsonl, usage, write_json


def _write_failure(run_path, case, config, signature, error, elapsed, calls, attempt):
    message = str(error).casefold()
    if "maximum input length" in message or "maximum input" in message and "tokens" in message:
        failure_class = "provider_input_length_limit"
        retryable = False
    elif type(error).__name__ == "BadRequestError":
        failure_class = "provider_bad_request"
        retryable = False
    else:
        failure_class = "provider_or_runtime_error"
        retryable = attempt < 2
    write_json(run_path / "failures" / f"{digest([case['case_id'], config['id'], signature, attempt, uuid.uuid4().hex])}.json", {
        "case_id": case["case_id"], "configuration": config["id"], "signature": signature,
        "error_type": type(error).__name__, "failure_class": failure_class,
        "retryable": retryable, "attempt": attempt, "elapsed_seconds": elapsed,
        "calls": calls, "status": "failed; retained in expected denominator",
    })
    return failure_class, retryable


def continue_run(benchmark="B2"):
    p5c.verify_freeze(True)
    cases, selection = p5c._load_selection(benchmark)
    safety_rows = p5c._safety_rows(benchmark)
    run_path = p5c.OUT / benchmark / "run"
    manifest_path = run_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    configurations = manifest["configurations"]
    identity = manifest["identity"]
    expected_signature = digest({"cases": cases, "configurations": configurations,
                                 "identity": identity, "version": VERSION})
    if expected_signature != manifest["signature"]:
        raise ValueError("Continuation refused: frozen run signature does not reproduce")
    if manifest["case_ids"] != [case["case_id"] for case in cases]:
        raise ValueError("Continuation refused: case order differs from the run manifest")
    if manifest["case_hashes"] != {case["case_id"]: digest(case) for case in cases}:
        raise ValueError("Continuation refused: case hashes differ from the run manifest")
    if manifest["identity"].get("phase5c_driver_sha256") != identity.get("phase5c_driver_sha256"):
        raise ValueError("Continuation refused: Phase 5C driver identity is inconsistent")

    adapter = p5c.production_adapter(p5c.ROOT / identity["corpus"])
    adapter.gateway.policy = p5c._policy()
    adapter.gateway.client = adapter.gateway.client.with_options(max_retries=0, timeout=90)
    runner = p5c._BoundAdapter(adapter, cases, safety_rows)

    failures_dir = run_path / "failures"
    failures_dir.mkdir(exist_ok=True)
    prior_failure_pairs = set()
    hard_limit_pairs = set()
    for path in failures_dir.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("signature") != manifest["signature"]:
            continue
        pair = (row.get("case_id"), row.get("configuration"))
        prior_failure_pairs.add(pair)
        if row.get("failure_class") == "provider_input_length_limit":
            hard_limit_pairs.add(pair)
    # The initial frozen collector recorded the provider error type and call
    # usage, but not the message. The exact provider limit was observed at the
    # console for this one pair and is frozen here without retaining input text.
    initial_failures = [(path, json.loads(path.read_text(encoding="utf-8")))
                        for path in failures_dir.glob("*.json")]
    for path, row in initial_failures:
        if row.get("signature") == manifest["signature"] and row.get("error_type") == "BadRequestError":
            case_id, config_id = row.get("case_id"), row.get("configuration")
            hard_limit_pairs.add((case_id, config_id))
            if "failure_class" not in row:
                row["failure_class"] = "provider_input_length_limit"
                row["retryable"] = False
                row["failure_diagnosis"] = "8,192-token provider input limit reached during history embedding; raw case text not stored"
                write_json(path, row)

    note = {
        "benchmark": benchmark,
        "run_signature": manifest["signature"],
        "continuation_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "External continuation of frozen collector response contract; keep identical case/config signature, per-case shuffle seed 154, adapter, input allowlist, safety decisions, model and context budget. On an unrecoverable pair error, append failure and continue; missing result remains missing in the frozen scorer denominator.",
        "deterministic_failure_pairs_skipped": sorted([list(x) for x in hard_limit_pairs]),
        "official_engine_modified": False,
        "case_selection_modified": False,
        "context_or_model_policy_modified": False,
    }
    note_path = run_path / "continuation_note.json"
    if note_path.exists():
        old = json.loads(note_path.read_text(encoding="utf-8"))
        for key in ("benchmark", "run_signature", "method", "deterministic_failure_pairs_skipped",
                    "official_engine_modified", "case_selection_modified", "context_or_model_policy_modified"):
            if old.get(key) != note.get(key):
                raise ValueError("Continuation note mismatch")
        note = old
    else:
        write_json(note_path, note)

    from backend.evaluate.unified.core import runtime_input
    signature = manifest["signature"]
    response_dir = run_path / "responses"
    failure_count = 0
    skipped_hard = 0
    newly_completed = 0
    expected = len(cases) * len(configurations)
    existing = len(list(response_dir.glob("*.json")))
    print(f"{benchmark}: continuation; expected={expected}; cached={existing}; known hard-limit pairs={len(hard_limit_pairs)}", flush=True)
    runner.install_shared_safety()
    try:
        for case in cases:
            order = list(configurations)
            if identity.get("execution_order") != "provided":
                random.Random("154|" + case["case_id"]).shuffle(order)
            for config in order:
                key = digest([case["case_id"], config, signature])
                dest = response_dir / f"{key}.json"
                if dest.exists():
                    saved = json.loads(dest.read_text(encoding="utf-8"))
                    if (saved.get("signature") != signature or saved.get("response_hash") != digest(saved.get("response"))
                            or saved.get("trace_hash") != digest(saved.get("trace", {}))):
                        raise ValueError("Existing Phase 5C response cache failed integrity checks")
                    if saved.get("status") == "ok":
                        continue
                pair = (case["case_id"], config["id"])
                if pair in hard_limit_pairs:
                    skipped_hard += 1
                    continue
                # Prior transient failure gets one resume attempt. New transient
                # failures receive at most two attempts in this continuation.
                attempts = 1 if pair in prior_failure_pairs else 2
                completed = False
                for attempt in range(1, attempts + 1):
                    started = time.perf_counter()
                    try:
                        result = runner(runtime_input(case), copy.deepcopy(config))
                        elapsed = time.perf_counter() - started
                        if not isinstance(result.get("response"), str):
                            raise ValueError("Adapter response must be text")
                        accounting = usage(result.get("calls", []), result.get("runtime_elapsed_seconds", elapsed))
                        row = {
                            "case_id": case["case_id"], "configuration": config["id"], "signature": signature,
                            "response": result["response"], "response_hash": digest(result["response"]),
                            "status": "ok", "trace": result.get("trace", {}), "usage": accounting,
                            "calls": result.get("calls", []), "trace_hash": digest(result.get("trace", {})),
                            "offline_indexing": usage(result.get("indexing_calls", []), result.get("indexing_seconds", 0)),
                            "indexing_calls": result.get("indexing_calls", []),
                            "collection_wall_seconds": elapsed,
                            "context_usage": result.get("context_usage", {}),
                        }
                        write_json(dest, row)
                        newly_completed += 1
                        completed = True
                        if newly_completed % 10 == 0:
                            print(f"  continuation generated {newly_completed} responses; total cached={existing+newly_completed}", flush=True)
                        break
                    except Exception as error:
                        failure_count += 1
                        failure_class, retryable = _write_failure(run_path, case, config, signature, error,
                                                                  time.perf_counter()-started,
                                                                  getattr(error, "calls", []), attempt)
                        prior_failure_pairs.add(pair)
                        if not retryable or failure_class == "provider_input_length_limit":
                            hard_limit_pairs.add(pair)
                            break
                if not completed and pair in hard_limit_pairs:
                    skipped_hard += 1
    finally:
        runner.restore_safety()

    note["continuation_completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    note["newly_completed_responses"] = newly_completed
    note["continuation_failures"] = failure_count
    note["unrecoverable_pairs"] = sorted([list(x) for x in hard_limit_pairs])
    write_json(note_path, note)
    completed_count = len(list(response_dir.glob("*.json")))
    print(f"{benchmark}: continuation ended; cached responses={completed_count}/{expected}; "
          f"new={newly_completed}; failures={failure_count}; hard-limit pairs={len(hard_limit_pairs)}; "
          f"known hard pairs skipped={skipped_hard}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("B1", "B2", "B3"), default="B2", nargs="?")
    continue_run(parser.parse_args().benchmark)
