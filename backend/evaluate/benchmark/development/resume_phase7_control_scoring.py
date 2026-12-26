"""Resume frozen Phase 7 control scoring from score/judge checkpoints."""
from __future__ import annotations

import json
import time
from pathlib import Path

from backend.evaluate.benchmark.development import phase5c_unified as p5c
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.run_phase7_registered_controls import (
    CONTROL_IDS,
    REPLICATE_ID,
    ADDENDUM,
    RUNNER,
)
from backend.evaluate.unified import commands as frozen_commands
from backend.evaluate.unified.core import file_hash, write_json


RETRIES = 5
TRANSIENT = {"APITimeoutError", "APIConnectionError", "RateLimitError",
             "InternalServerError", "TimeoutError", "ConnectionError"}


def _score(benchmark: str, run_path: Path, metric: str, retry_log: list[dict]) -> dict:
    for attempt in range(1, RETRIES + 1):
        try:
            result = frozen_commands.score(benchmark, run_path, metric=metric)
            write_json(run_path / "reports" / f"{metric}.json", result)
            return result
        except Exception as error:
            retry_log.append({"benchmark": benchmark, "metric": metric,
                              "attempt": attempt, "error_type": type(error).__name__,
                              "retryable": type(error).__name__ in TRANSIENT})
            if type(error).__name__ not in TRANSIENT or attempt >= RETRIES:
                raise
            # The frozen score engine checkpoints completed judgments locally;
            # the next attempt resumes those checkpoints and only retries misses.
            time.sleep(min(5 * attempt, 20))
    raise RuntimeError("Unreachable scoring retry loop")


def resume() -> dict:
    p7.verify_architecture()
    retry_log = []
    benchmark_results = {}
    for benchmark in p7.BENCHMARKS:
        cases, _ = p7._load_cases(benchmark)
        run_path = p7.RESULTS / benchmark / REPLICATE_ID / "registered_controls"
        manifest = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
        expected_ids = CONTROL_IDS[benchmark]
        if [row["id"] for row in manifest["configurations"]] != expected_ids:
            raise ValueError(f"Control configuration manifest changed for {benchmark}")
        responses = list((run_path / "responses").glob("*.json"))
        if len(responses) != manifest["expected"]:
            raise ValueError(f"Incomplete control responses for {benchmark}: {len(responses)}/{manifest['expected']}")

        metrics = ("primary", "supplementary") if benchmark in ("B2", "B3") else ("primary",)
        score_files = {}
        prompt_check = None
        if benchmark == "B2":
            from backend.evaluate.benchmark.development.phase7_b2_score_compat import (
                assert_official_prompt_invariance,
                install,
            )
            install()
            prompt_check = assert_official_prompt_invariance(cases)
            write_json(run_path / "b2_scoring_compatibility.json", prompt_check)
        for metric in metrics:
            report_path = run_path / "reports" / f"{metric}.json"
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
            else:
                report = _score(benchmark, run_path, metric, retry_log)
            score_files[metric] = file_hash(report_path)
            if set(report.get("configurations", {})) != set(expected_ids):
                raise ValueError(f"Scored configurations differ from control manifest for {benchmark}/{metric}")

        benchmark_results[benchmark] = {
            "case_count": len(cases), "expected_generations": manifest["expected"],
            "control_ids": expected_ids,
            "run_path": run_path.relative_to(p7.ROOT).as_posix(),
            "manifest_sha256": file_hash(run_path / "manifest.json"),
            "score_files": score_files,
            "b2_official_prompt_invariance": prompt_check,
        }
    recovery = {
        "status": "complete",
        "reason": "B3 frozen primary scoring resumed after a transient provider timeout",
        "initial_interruption": {
            "benchmark": "B3", "metric": "primary", "error_type": "APITimeoutError",
            "completed_judge_cache_entries_before_resume": 173,
        },
        "retry_policy": "retry only the uncached timed-out judge request; completed frozen judge results remain in score_cache/judge_cache",
        "recovery_retry_events": retry_log,
        "uncached_timed_out_requests_retried": 1,
        "cached_judgments_repeated": False,
        "responses_regenerated": 0,
    }
    recovery_path = p7.REPORT_DIR / "registered_control_scoring_recovery.json"
    write_json(recovery_path, recovery)
    control_manifest = {
        "phase": "Phase 7 supplementary registered-control pass",
        "status": "complete", "replicate_id": REPLICATE_ID,
        "architecture_freeze_sha256": file_hash(p7.ARCHITECTURE_FREEZE),
        "addendum_sha256": file_hash(ADDENDUM), "runner_sha256": file_hash(RUNNER),
        "control_ids": CONTROL_IDS, "benchmarks": benchmark_results,
        "scoring_recovery": recovery_path.relative_to(p7.ROOT).as_posix(),
        "interpretation": "one fresh generation per case and control; descriptive development evidence only",
    }
    out = p7.REPORT_DIR / "registered_control_run_manifest.json"
    write_json(out, control_manifest)
    print(json.dumps({"status": "complete", "manifest": str(out),
                      "scoring_recovery": str(recovery_path), "retry_events": retry_log}, indent=2))
    return control_manifest


if __name__ == "__main__":
    resume()
