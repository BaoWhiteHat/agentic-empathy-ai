"""Local paired analysis for B1. A = archived, B = rescored archive, C = revised."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parent / "results"
OLD = RESULTS / "b1_500"
OUT = RESULTS / "b1_500_no_overlap"
KEY = ["sp_id", "benchmark_mode", "config"]
CONFIGS = ["Baseline", "RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline"]
COLS = {"ER_score": "ER", "IP_score": "IP", "EX_score": "EX", "total_score": "Total"}
METRICS = list(COLS.values())
PAIRS = [
    ("RAG", "Baseline"), ("Agentic", "Baseline"), ("Agentic", "RAG"),
    ("Agentic", "Full pipeline"), ("RAG", "RAG+Memory"), ("RAG", "RAG+OCEAN"),
    ("RAG", "Full pipeline"),
]


def save(frame, filename):
    frame.to_csv(OUT / filename, index=False)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def validate(frame, posts):
    frame = frame.set_index(KEY, verify_integrity=True).sort_index()
    expected = pd.MultiIndex.from_product([posts.index, ["clean"], CONFIGS], names=KEY)
    if not frame.index.equals(expected.sort_values()):
        raise ValueError("Expected 500 clean posts × six configurations")
    if not (frame.index.get_level_values("sp_id").map(posts) == frame.seeker_post).all():
        raise ValueError("Seeker text mismatch")
    if frame.response.str.strip().eq("").any():
        raise ValueError("Missing response")
    return frame


def scores(path, generated, posts):
    frame = validate(read(path), posts).rename(columns=COLS)
    if not frame.response.equals(generated.response):
        raise ValueError(f"Generated and scored responses differ in {path.name}")
    frame[METRICS] = frame[METRICS].apply(pd.to_numeric)
    if not frame[METRICS[:3]].isin([0, 1, 2]).all().all():
        raise ValueError("Invalid score")
    if not frame[METRICS[:3]].sum(axis=1).eq(frame.Total).all():
        raise ValueError("Invalid total")
    return frame.reset_index(level="benchmark_mode", drop=True)


def group(frame, config):
    return frame.xs(config, level="config").sort_index()


def summarize(frame):
    groups = frame.groupby(level="config")[METRICS]
    table = pd.concat([groups.size().rename("N"), groups.mean(), groups.std().add_suffix("_std")], axis=1)
    return table.loc[CONFIGS].reset_index().assign(benchmark_mode="clean")


def compare(a, b, name_a, name_b, scope):
    # Sort by sp_id first. Use the same paired draws for all four dimensions.
    if not a.index.equals(b.index) or not a.index.is_unique or a.empty:
        raise ValueError("Unpaired data")
    delta = (a[METRICS] - b[METRICS]).to_numpy()
    rng = np.random.default_rng(42)
    means = np.empty((10000, 4))
    for start in range(0, len(means), 250):
        indices = rng.integers(len(a), size=(250, len(a)))
        means[start:start + 250] = delta[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    rows = []
    for i, metric in enumerate(METRICS):
        diff = delta[:, i]
        stat, p = wilcoxon(diff, zero_method="wilcox", alternative="two-sided") if diff.any() else (0, 1)
        rows.append(dict(scope=scope, config_a=name_a, config_b=name_b, metric=metric,
                         n_pairs=len(a), n_nonzero_diffs=np.count_nonzero(diff),
                         mean_a=a[metric].mean(), mean_b=b[metric].mean(), mean_diff=diff.mean(),
                         ci95_low=low[i], ci95_high=high[i], mae=np.abs(diff).mean(),
                         wins=(diff > 0).sum(), ties=(diff == 0).sum(), losses=(diff < 0).sum(),
                         test_name="Wilcoxon signed-rank", statistic=stat, p_value=p))
    return pd.DataFrame(rows)


def holm(tests):
    # Holm adjustment within the family supplied by the caller.
    tests = pd.concat(tests, ignore_index=True)
    p = tests.p_value.sort_values()
    tests["p_holm"] = (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return tests


def historical(sets):
    tables, dists, contrasts = [], [], []
    for label, frame in sets.items():
        tables.append(summarize(frame).assign(dataset=label))
        for config in CONFIGS:
            for metric in METRICS:
                counts = group(frame, config)[metric].value_counts()
                for score in range(7 if metric == "Total" else 3):
                    count = counts.get(score, 0)
                    dists.append(dict(dataset=label, config=config, metric=metric,
                                      score=score, count=count, pct=100 * count / counts.sum()))
    for current, reference in [("B", "A"), ("C", "B")]:
        if current not in sets:
            continue
        pairs = [compare(group(sets[current], c), group(sets[reference], c), current, reference, c)
                 for c in CONFIGS]
        contrasts.append(holm(pairs))
    save(pd.concat(tables), "historical_vs_revised.csv")
    save(pd.concat(contrasts), "historical_comparisons.csv")
    save(pd.DataFrame(dists), "score_distributions.csv")
    transitions = []
    pairs = [("A_to_B", sets["A"], sets["B"])]
    if "C" in sets:
        pairs.append(("Baseline_to_RAG", group(sets["C"], "Baseline"), group(sets["C"], "RAG")))
    for label, before, after in pairs:
        for metric in METRICS:
            joined = pd.DataFrame({"before": before[metric], "after": after[metric]})
            counts = joined.value_counts().reset_index(name="count")
            transitions.append(counts.assign(metric=metric, contrast=label))
    save(pd.concat(transitions), "score_transitions.csv")
    agreement = sets["B"][METRICS].eq(sets["A"][METRICS])
    print("B vs A exact matches", agreement.sum().to_dict(), "of", len(agreement))


def route(flags):
    if flags is None:
        return "Bypass"
    return "+".join(name for name in ["RAG", "Memory", "OCEAN"] if flags["use_" + name.lower()]) or "None"


def telemetry(generated):
    events = {}
    calls, routes, safety = [], [], []
    with (OUT / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            key = tuple(event[k] for k in KEY)
            if key in events or key not in generated.index or event["row"]["response"] != generated.at[key, "response"]:
                raise ValueError("Event key or response mismatch")
            events[key] = event
            config = event["config"]
            for call in event["calls"]:
                calls.append(dict(call, config=config, phase="full"))
            safety.append(dict(config=config, risk_type=event["row"]["risk_type"],
                               risk_level=event["row"]["risk_level"], override=event["safety_override"] or "none",
                               latency_s=event["latency_s"]))
            if config == "Agentic":
                raw = route(event["router_decision"])
                effective = route(event["effective_flags"])
                risk = event["row"]["risk_type"]
                category = {"self_harm_or_suicide": "Safety bypass",
                            "clinical_boundary": "Clinical boundary"}.get(risk, effective)
                routes.append(dict(sp_id=key[0], benchmark_mode=key[1], risk_type=risk,
                                   router=raw, effective=effective, category=category,
                                   safety_override=event["safety_override"], **event["effective_flags"]))
    if len(events) != len(generated):
        raise ValueError("Missing events")
    decisions = pd.DataFrame(routes).sort_values("sp_id")
    save(decisions, "router_decisions_b1_500.csv")
    dist = []
    for stage in ["router", "effective", "category"]:
        counts = decisions[stage].value_counts()
        if stage == "category":
            labels = ["RAG", "RAG+Memory", "RAG+OCEAN", "Safety bypass", "Clinical boundary"]
            counts = counts.reindex(list(dict.fromkeys(labels + list(counts.index))), fill_value=0)
        dist.append(counts.rename_axis("combo").reset_index(name="count").assign(
            stage=stage, pct_of_scope=lambda x: x["count"] / len(decisions), pct=lambda x: x.pct_of_scope * 100))
    save(pd.concat(dist), "router_analysis_b1_500.csv")
    observed = pd.DataFrame(safety)
    save(observed.groupby(["config", "risk_type", "risk_level", "override"]).size().reset_index(name="count"),
         "safety_analysis_b1_500.csv")
    save(observed.groupby("config").latency_s.agg(["count", "mean", "median", "sum"]).reset_index(),
         "end_to_end_seconds.csv")
    for phase, path in [("smoke", OUT / "smoke/events.jsonl"), ("failed", OUT / "failures.jsonl"),
                        ("smoke_failed", OUT / "smoke/failures.jsonl")]:
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    event = json.loads(line)
                    for call in event["calls"]:
                        calls.append(dict(call, config=event["config"], phase=phase))
    by_api = pd.DataFrame(calls).groupby(["phase", "config", "kind", "model", "temperature"], dropna=False)
    usage = by_api[["prompt_tokens", "completion_tokens", "cached_tokens", "total_tokens", "latency_s"]].sum(min_count=1)
    usage["calls"] = by_api.size()
    usage["mean_latency_s"] = by_api.latency_s.mean()
    # Standard USD per million tokens. A cached input token is included in prompt_tokens.
    usage["estimated_usd"] = np.where(usage.index.get_level_values("kind") == "embedding",
        usage.prompt_tokens * .02,
        usage.prompt_tokens * .15 - usage.cached_tokens.fillna(0) * .075 +
        usage.completion_tokens * .60) / 1e6
    save(usage.reset_index(), "usage.csv")
    return events, decisions


def matched_analysis(frame, events, decisions):
    agent, rag = group(frame, "Agentic"), group(frame, "RAG")
    ids = decisions.loc[decisions.effective.eq("RAG"), "sp_id"]
    details = []
    for post in ids:
        a, b = [events[post, "clean", c] for c in ("Agentic", "RAG")]
        calls = [[call for call in e["calls"] if call["kind"] == "generation"] for e in (a, b)]
        if any(len(x) != 1 for x in calls):
            raise ValueError("Unexpected generation call count in RAG-only subset")
        x, y = [v[0] for v in calls]
        pair = dict(sp_id=post, response_equal=agent.at[post, "response"] == rag.at[post, "response"],
                    prompt_equal=x["messages"] == y["messages"], retrieval_equal=a["retrieved_ids"] == b["retrieved_ids"],
                    common_ids=len(set(a["retrieved_ids"]) & set(b["retrieved_ids"])),
                    same_fingerprint=x.get("system_fingerprint")==y.get("system_fingerprint"),
                    safety_equal=a["safety"] == b["safety"], risk_type=a["row"]["risk_type"],
                    fixed_route=route(b["effective_flags"]))
        for role in ("system", "user"):
            pair[role + "_equal"] = ([m for m in x["messages"] if m["role"] == role] ==
                                     [m for m in y["messages"] if m["role"] == role])
        for name, call, side in (("agentic", x, agent), ("fixed", y, rag)):
            for field in ("model", "response_model", "temperature", "system_fingerprint", "prompt_hash"):
                pair[name + "_" + field] = call.get(field)
            for metric in METRICS:
                pair[name + "_" + metric] = side.at[post, metric]
        details.append(pair)
    save(pd.DataFrame(details), "agentic_fixed_rag_pairs.csv")
    if len(ids):
        tests = compare(agent.loc[ids], rag.loc[ids], "Agentic", "RAG", "Agentic effective RAG-only")
        save(holm([tests]), "agentic_fixed_rag_statistics.csv")
        strata = []
        for (same, fingerprint), part in pd.DataFrame(details).groupby(["prompt_equal", "same_fingerprint"]):
            delta = agent.loc[part.sp_id, METRICS] - rag.loc[part.sp_id, METRICS]
            strata.append(dict(prompt_equal=same, same_fingerprint=fingerprint, N=len(part),
                               identical=part.response_equal.sum(), **delta.mean().to_dict()))
        save(pd.DataFrame(strata), "agentic_strata.csv")


def text_features(frame):
    from transformers import RobertaTokenizer
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base", local_files_only=True,
                                               revision="e2da8e2f811d1448a5b465c236feacd80ffbac7b")
    rows = []
    for (_, config), row in frame.iterrows():
        ids = tokenizer.encode(row.response, add_special_tokens=False, verbose=False)
        visible = tokenizer.decode(ids[:62], clean_up_tokenization_spaces=False)
        question = "visible" if "?" in visible else ("late" if "?" in row.response else "absent")
        rows.append(dict(config=config, risk_type=row.risk_type, question=question,
                         words=len(row.response.split()), tokens=len(ids), truncated=len(ids) > 62,
                         sorry="sorry" in row.response.casefold(), ER=row.ER, IP=row.IP, EX=row.EX))
    features = pd.DataFrame(rows)
    for col in ["question", "risk_type"]:
        groups = features.groupby(["config", col])
        save(groups.mean(numeric_only=True).assign(N=groups.size()).reset_index(), f"response_by_{col}.csv")
    save(features.groupby("config").mean(numeric_only=True).reset_index(), "response_features.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical-only", action="store_true")
    args = parser.parse_args()
    posts = read(OLD / "test_seekers_b1_500.csv").set_index("sp_id", verify_integrity=True).seeker_post
    if len(posts) != 500:
        raise ValueError("Expected 500 evaluation IDs")
    generated = validate(read(OLD / "generated_responses_b1_500.csv"), posts)
    sets = {"A": scores(OLD / "scored_responses_b1_500.csv", generated, posts),
            "B": scores(OUT / "historical_rescored.csv", generated, posts)}
    if not args.historical_only:
        generated = validate(read(OUT / "generated_responses_b1_500.csv"), posts)
        frame = sets["C"] = scores(OUT / "scored_responses_b1_500.csv", generated, posts)
        events, decisions = telemetry(generated)
        matched_analysis(frame, events, decisions)
        save(summarize(frame), "summary_results_b1_500.csv")
        tests = holm([compare(group(frame, x), group(frame, y), x, y, "clean") for x, y in PAIRS])
        save(tests, "statistical_tests_b1_500.csv")
        text_features(frame)
    historical(sets)


if __name__ == "__main__":
    main()
