"""Audit preserved B1 score files without changing any source artifact."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FILES = {
    "original_saved": RESULTS / "b1_500" / "scored_responses_b1_500.csv",
    "archived_gpu_historical_rescore": RESULTS / "b1_500_no_overlap" / "historical_rescored.csv",
    "current_cpu_historical_rescore": RESULTS / "b1_500_research_v3" / "historical_rescored.csv",
}
KEY = ["sp_id", "benchmark_mode", "config"]
SCORES = ["ER_score", "IP_score", "EX_score", "total_score"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(name: str) -> pd.DataFrame:
    frame = pd.read_csv(FILES[name])
    missing = set(KEY + SCORES) - set(frame.columns)
    if missing:
        raise ValueError(f"{FILES[name]} missing columns: {sorted(missing)}")
    if frame.duplicated(KEY).any():
        raise ValueError(f"{FILES[name]} has duplicate score keys")
    return frame[KEY + SCORES].set_index(KEY).sort_index()


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    common = a.index.intersection(b.index)
    if len(common) != len(a) or len(common) != len(b):
        raise ValueError(f"Score key mismatch: {len(a)} vs {len(b)}, common={len(common)}")
    left, right = a.loc[common], b.loc[common]
    out = {"n": len(common), "dimensions": {}}
    for col in SCORES:
        diff = left[col].ne(right[col])
        out["dimensions"][col] = {
            "different_rows": int(diff.sum()),
            "left_mean": float(left[col].mean()),
            "right_mean": float(right[col].mean()),
            "mean_difference_left_minus_right": float((left[col] - right[col]).mean()),
        }
    swaps = (
        left["ER_score"].eq(right["ER_score"])
        & left["total_score"].eq(right["total_score"])
        & left["IP_score"].ne(right["IP_score"])
        & left["EX_score"].ne(right["EX_score"])
        & left["IP_score"].eq(right["EX_score"])
        & left["EX_score"].eq(right["IP_score"])
    )
    out["ip_ex_exact_swap_rows_with_er_total_unchanged"] = int(swaps.sum())
    return out


def main() -> None:
    frames = {name: read(name) for name in FILES}
    result = {
        "created_utc_date": "2026-12-14",
        "scope": "B1 case-level score reconciliation; source CSVs are read-only",
        "files": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
            for name, path in FILES.items()
        },
        "comparisons": {
            "archived_gpu_vs_current_cpu_historical": compare(
                frames["archived_gpu_historical_rescore"],
                frames["current_cpu_historical_rescore"],
            ),
            "original_saved_vs_current_cpu_historical": compare(
                frames["original_saved"], frames["current_cpu_historical_rescore"]
            ),
        },
        "interpretation": (
            "The current CPU historical rescore is used for matched B1 change comparisons. "
            "The archived GPU/CPU IP/EX dimension disagreement is unresolved; do not attribute "
            "dimension-specific historical changes across those scorer runs. Exact score equality "
            "between two score files does not establish that either implementation is correct."
        ),
    }
    target = RESULTS / "b1_500_research_v3" / "score_reconciliation_audit.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
