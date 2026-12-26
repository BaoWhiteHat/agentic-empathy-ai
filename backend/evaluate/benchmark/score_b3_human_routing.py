"""Score independent Phase 3 routing annotations without rerunning responses.

Usage from results/b3_mixed_revised:
python score_b3_human_routing.py human_annotation/routing_annotator_1.csv \
  human_annotation/routing_annotator_2.csv --router routing_decisions_effective_routes.csv
Add --adjudication route_adjudication_queue_filled.csv after resolving disagreements.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

LABELS = ["rag_only", "memory", "ocean", "both", "none"]
RELEVANCE = ["memory_relevance_0_2", "ocean_relevance_0_2", "rag_relevance_0_2"]


def clean_route(value: Any) -> str:
    return str(value).strip().casefold().replace(" ", "_") if pd.notna(value) else ""


def acceptable_set(row: pd.Series) -> set[str]:
    values = {clean_route(row.get("preferred_route", ""))}
    raw = row.get("acceptable_alternative_routes", "")
    if pd.notna(raw):
        for part in str(raw).replace(";", ",").replace("|", ",").split(","):
            if part.strip():
                values.add(clean_route(part))
    return {x for x in values if x in LABELS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("annotator1")
    parser.add_argument("annotator2")
    parser.add_argument("--router", help="routing_decisions_effective_routes.csv from this frozen run")
    parser.add_argument("--adjudication", help="Filled route_adjudication_queue_filled.csv")
    parser.add_argument("--output", default="human_routing_results.json")
    args = parser.parse_args()
    a1 = pd.read_csv(args.annotator1, dtype={"case_id": str})
    a2 = pd.read_csv(args.annotator2, dtype={"case_id": str})
    joined = a1.merge(a2, on="case_id", suffixes=("_a1", "_a2"), validate="one_to_one")
    valid = joined["preferred_route_a1"].notna() & joined["preferred_route_a2"].notna()
    labeled = joined.loc[valid]
    out: dict[str, Any] = {
        "n_common_cases": int(len(joined)),
        "n_route_labeled_by_both": int(valid.sum()),
        "raw_route_agreement": float((labeled.preferred_route_a1.map(clean_route) == labeled.preferred_route_a2.map(clean_route)).mean()) if len(labeled) else None,
        "cohen_kappa_route": float(cohen_kappa_score(labeled.preferred_route_a1.map(clean_route), labeled.preferred_route_a2.map(clean_route), labels=LABELS)) if len(labeled) else None,
        "route_confusion": confusion_matrix(labeled.preferred_route_a1.map(clean_route), labeled.preferred_route_a2.map(clean_route), labels=LABELS).tolist() if len(labeled) else [],
        "route_disagreement_case_ids": labeled.loc[labeled.preferred_route_a1.map(clean_route) != labeled.preferred_route_a2.map(clean_route), "case_id"].astype(str).tolist(),
        "classification_report_a2_vs_a1": classification_report(labeled.preferred_route_a1.map(clean_route), labeled.preferred_route_a2.map(clean_route), labels=LABELS, output_dict=True, zero_division=0) if len(labeled) else {},
    }
    router_joined = None
    for column in RELEVANCE:
        left, right = joined.get(column + "_a1"), joined.get(column + "_a2")
        if left is None or right is None:
            continue
        pair = left.notna() & right.notna()
        out[column] = {
            "n": int(pair.sum()),
            "raw_agreement": float((left[pair].astype(str) == right[pair].astype(str)).mean()) if pair.any() else None,
            "cohen_kappa": float(cohen_kappa_score(left[pair].astype(str), right[pair].astype(str))) if pair.any() else None,
            "disagreement_case_ids": joined.loc[pair & (left.astype(str) != right.astype(str)), "case_id"].astype(str).tolist(),
        }
    if args.router:
        router = pd.read_csv(args.router, dtype={"case_id": str})
        key_path = Path(args.router).resolve().parent / "human_blind_case_key_private.json"
        if not key_path.exists():
            key_path = Path(args.router).resolve().parent.parent / "human_blind_case_key_private.json"
        private = json.loads(key_path.read_text(encoding="utf-8"))
        original_to_anon = {v: k for k, v in private["routing"].items()}
        router["case_id"] = router["case_id"].astype(str).map(original_to_anon)
        router = router.dropna(subset=["case_id"])
        joined_router = joined.merge(router[["case_id", "effective_route"]], on="case_id", how="inner", validate="one_to_one")
        router_joined = joined_router
        out["router_vs_annotator1"] = compare_router(joined_router, "a1")
        out["router_vs_annotator2"] = compare_router(joined_router, "a2")
    if args.adjudication:
        adjudication = pd.read_csv(args.adjudication, dtype={"case_id": str})
        merged = joined.merge(adjudication, on="case_id", how="inner", suffixes=("", "_adj"), validate="one_to_one")
        if router_joined is not None:
            merged = merged.merge(router_joined[["case_id", "effective_route"]], on="case_id", how="inner", validate="one_to_one")
            route_column = "effective_route"
            merged["adjudicated_route"] = merged["adjudicated_route"].map(clean_route)
            single = merged["adjudicated_route"].isin(["rag_only", "memory", "ocean"])
            out["router_vs_adjudicated_single_label"] = {
                "n": int(single.sum()),
                "exact_route_accuracy": float((merged.loc[single, route_column].map(clean_route) == merged.loc[single, "adjudicated_route"]).mean()) if single.any() else None,
            }
            accepted = []
            for _, row in merged.iterrows():
                raw = str(row.get("acceptable_routes_adjudicated", ""))
                alts = set(raw.replace(";", ",").replace("|", ",").split(","))
                labels = {clean_route(row.get("adjudicated_route", "")), *(clean_route(x) for x in alts)}
                labels.discard("")
                accepted.append(clean_route(row.get(route_column, "")) in labels)
            out["router_vs_adjudicated_acceptable_route_accuracy"] = float(sum(accepted) / len(accepted)) if accepted else None
            out["both_required_cases"] = {"n": int((merged.adjudicated_route == "both").sum()),
                                           "production_router_full_coverage": int(((merged.adjudicated_route == "both") & (merged.effective_route == "both")).sum())}
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def compare_router(frame: pd.DataFrame, suffix: str) -> dict[str, Any]:
    human_col = f"preferred_route_{suffix}"
    valid = frame[human_col].notna()
    human = frame.loc[valid, human_col].map(clean_route)
    predicted = frame.loc[valid, "effective_route"].map(clean_route)
    accepted = []
    for _, row in frame.loc[valid].iterrows():
        labels = acceptable_set(pd.Series({
            "preferred_route": row.get(human_col),
            "acceptable_alternative_routes": row.get(f"acceptable_alternative_routes_{suffix}", ""),
        }))
        accepted.append(clean_route(row.get("effective_route", "")) in labels)
    single = human.isin(["rag_only", "memory", "ocean"])
    return {
        "n_labeled": int(valid.sum()),
        "single_label_n": int(single.sum()),
        "exact_route_accuracy_single_label": float((human[single] == predicted[single]).mean()) if single.any() else None,
        "acceptable_route_accuracy": float(sum(accepted) / len(accepted)) if accepted else None,
        "macro_f1_single_label": float(classification_report(human[single], predicted[single], labels=LABELS[:3], output_dict=True, zero_division=0)["macro avg"]["f1-score"]) if single.any() else None,
    }


if __name__ == "__main__":
    main()
