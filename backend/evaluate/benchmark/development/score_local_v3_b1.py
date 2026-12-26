"""Score local B1 outputs with the unchanged EPITOME classifiers."""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import torch

from local_v3_common import BACKEND, BENCH, RESULTS, rows, sha, write_json
sys.path.insert(0, str(BENCH))
from epitome_scorer import BiEncoderAttentionWithRationaleClassification, EpitomeScorer, RobertaTokenizer
from run_local_v3_b1 import CONFIGS, OUT


def pair_key(post, answer):
    return hashlib.sha256(json.dumps([post, answer], ensure_ascii=False).encode()).hexdigest()


def paired(a, b):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(42)
    draws = np.concatenate([delta[rng.integers(len(delta), size=(250, len(delta)))].mean(axis=1) for _ in range(80)])
    return {"mean_difference": float(delta.mean()), "ci95": np.quantile(draws, [.025, .975]).tolist(),
            "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()), "losses": int((delta < 0).sum())}


def main(reuse_from=None):
    data = rows(OUT / "cases.jsonl")
    if len(data) != 500 or len({r["case_id"] for r in data}) != 500:
        raise ValueError("B1 generation is incomplete")
    if any(set(r["arms"]) != set(CONFIGS) for r in data):
        raise ValueError("Incomplete matched B1 arms")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base", local_files_only=True)
    pairs = {pair_key(r["seeker_post"], arm["response"]): (r["seeker_post"], arm["response"])
             for r in data for arm in r["arms"].values()}
    all_scores = {}
    for dim in ("ER", "IP", "EX"):
        path = OUT / f"scores_{dim}.json"
        weight = BENCH / f"models/reddit_{dim}.pth"
        signature = {"cases": sha(OUT / "cases.jsonl"), "weight": sha(weight),
                     "scorer": sha(BENCH / "epitome_scorer.py"), "device": str(device), "precision": "float32"}
        stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"signature": signature, "scores": {}}
        if stored["signature"] != signature:
            raise ValueError("Scoring checkpoint signature changed")
        scores = stored["scores"]
        if reuse_from is not None:
            prior = json.loads((reuse_from / f"scores_{dim}.json").read_text(encoding="utf-8"))
            if any(prior["signature"].get(k) != signature[k] for k in ("weight", "scorer", "device", "precision")):
                raise ValueError("Prior score cache is incompatible")
            for key in pairs:
                if key in prior["scores"]:
                    scores.setdefault(key, prior["scores"][key])
        model = BiEncoderAttentionWithRationaleClassification()
        model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True, mmap=True), strict=True)
        model.eval().to(device)
        scorer = EpitomeScorer.__new__(EpitomeScorer)
        scorer.tokenizer, scorer.models, scorer.device = tokenizer, {dim: model}, device
        for i, (key, (post, answer)) in enumerate(pairs.items(), 1):
            if key not in scores:
                scores[key] = int(scorer.score(post, answer)[dim])
            if i % 100 == 0 or i == len(pairs):
                write_json(path, stored)
                print(f"{dim} {i}/{len(pairs)}", flush=True)
        all_scores[dim] = scores
        del scorer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output = []
    for case in data:
        for config in CONFIGS:
            arm = case["arms"][config]
            key = pair_key(case["seeker_post"], arm["response"])
            values = {dim: all_scores[dim][key] for dim in ("ER", "IP", "EX")}
            output.append({"case_id": case["case_id"], "config": config, "risk_type": arm["safety"]["risk_type"],
                           **values, "total": sum(values.values())})
    with (OUT / "scored.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    by_config = {name: [r for r in output if r["config"] == name] for name in CONFIGS}
    summary = {name: {dim: float(np.mean([r[dim] for r in by_config[name]])) for dim in ("ER", "IP", "EX", "total")}
               for name in CONFIGS}
    comparisons = {}
    for a in CONFIGS:
        if a == "Agentic":
            continue
        comparisons[a] = {dim: paired([r[dim] for r in by_config["Agentic"]], [r[dim] for r in by_config[a]])
                          for dim in ("ER", "IP", "EX", "total")}
    normal = {name: [r for r in by_config[name] if r["risk_type"] == "normal_support"] for name in CONFIGS}
    write_json(OUT / "analysis.json", {"designation": "local-model development regression", "n": len(data),
               "means": summary, "agentic_minus": comparisons, "normal_count": len(normal["Agentic"]),
               "normal_means": {name: {dim: float(np.mean([r[dim] for r in values])) for dim in ("ER", "IP", "EX", "total")}
                                for name, values in normal.items()}, "scorer_device": str(device),
               "uncertainty": "20,000 paired case bootstrap draws, unadjusted intervals"})


if __name__ == "__main__":
    main()
