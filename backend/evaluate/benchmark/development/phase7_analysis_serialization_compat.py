"""Deterministic JSON serialization shim for Phase 7 route-set summaries.

All analysis calculations remain in the frozen analyzer. This adapter only
serializes selected evidence ID sets as sorted JSON arrays.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from backend.evaluate.benchmark.development import analyze_phase7


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run() -> dict:
    root = Path(__file__).resolve().parents[4]
    old_json = analyze_phase7.json

    def dumps(value, *args, **kwargs):
        def default(item):
            if isinstance(item, set):
                return sorted(item)
            raise TypeError(f"Unsupported analysis JSON value: {type(item).__name__}")
        kwargs["default"] = default
        return json.dumps(value, *args, **kwargs)

    analyze_phase7.json = SimpleNamespace(dumps=dumps, loads=json.loads)
    audit = {
        "purpose": "serialize selected-evidence ID sets in the frozen Phase 7 analysis without changing calculations",
        "analysis_source_sha256": _sha(Path(analyze_phase7.__file__)),
        "compatibility_adapter_sha256": _sha(Path(__file__)),
        "set_serialization": "sorted arrays",
        "scoring_or_statistics_changed": False,
    }
    out = root / "backend/evaluate/benchmark/results/phase7_stability/analysis_serialization_compatibility.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        return analyze_phase7.analyze()
    finally:
        analyze_phase7.json = old_json


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"],
                      "supported_default": result["decision"]["supported_default"],
                      "missing_primary_responses": result["missing_primary_responses"],
                      "missing_primary_scores": result["missing_primary_scores"]}, indent=2))
