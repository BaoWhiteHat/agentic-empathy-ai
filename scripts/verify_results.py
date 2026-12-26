"""Verify the BME11 public aggregate release and optionally recompute its means."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "bme11" / "results"
DESIGN = {"B1": 500, "B2": 200, "B3": 270}
LIMITS = {"B1": 6, "B2": 1, "B3": 3}
FINAL = "AGENTIC_B_CONTEXT_REVISED"
ARMS = {"BASELINE", "NAIVE_FULL_BM25", "FILTERED_FULL", "AGENTIC_B", FINAL}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_release():
    frozen = json.loads((RESULTS.parent / "checksums.json").read_text(encoding="utf-8"))
    for name, expected in frozen.items():
        with (RESULTS / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                    f"Aggregate checksum differs: {name}")
    rows = csv_rows(RESULTS / "RESULTS_VERIFIED.csv")
    all_rows = [row for row in rows if row["scope"] == "all"]
    expected_groups = {(bench, arm) for bench in DESIGN for arm in ARMS}
    require(len(all_rows) == len(expected_groups), "Wrong number of aggregate rows")
    actual = {}
    for row in all_rows:
        bench, arm = row["benchmark"], row["architecture"]
        require(int(row["n"]) == DESIGN[bench], f"Wrong denominator: {bench}/{arm}")
        actual[bench, arm] = float(row["mean"])
    require(set(actual) == expected_groups, "Architecture coverage changed")
    for bench, score in zip(DESIGN, (2.332, 0.615, 2.833068783068783), strict=True):
        require(math.isclose(actual[bench, FINAL], score, abs_tol=1e-12), f"Wrong final {bench} score")
    return actual


def verify_cases(path, expected):
    rows = csv_rows(path)
    values = defaultdict(list)
    cases = defaultdict(set)
    seen = set()
    provenance = Counter()
    for row in rows:
        bench, arm, case = row["benchmark"], row["architecture"], row["case_id"]
        key = bench, arm, case
        require(key not in seen, "Duplicate benchmark/arm/case row")
        seen.add(key)
        score = float(row["primary"])
        require(0 <= score <= LIMITS[bench], f"Invalid score for {bench}")
        values[bench, arm].append(score)
        cases[bench, arm].add(case)
        if arm == FINAL:
            provenance[row["provenance"]] += 1
    require(set(values) == set(expected), "Per-case architecture coverage differs")
    require(len(rows) == 4850, "Wrong per-case row count")
    for (bench, arm), scores in values.items():
        require(len(scores) == DESIGN[bench], f"Wrong per-case denominator: {bench}/{arm}")
        require(cases[bench, arm] == cases[bench, FINAL], f"Unmatched case IDs: {bench}/{arm}")
        require(math.isclose(mean(scores), expected[bench, arm], abs_tol=1e-12),
                f"Per-case mean differs: {bench}/{arm}")
    require(provenance == {"new_generation": 444, "new_generation_sanitized": 2,
                           "pilot_reuse": 60, "restricted_replay": 464}, "Provenance changed")
    print("Verified 4,850 scores over 970 matched cases and all 15 means")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-case", type=Path)
    args = parser.parse_args()
    try:
        scores = verify_release()
        if args.per_case:
            verify_cases(args.per_case, scores)
        else:
            print("Verified public BME11 aggregate checksums and denominators")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Research verification failed: {exc}\n")


if __name__ == "__main__":
    main()
