"""One-shot external validation on the unseen remainder of expert-labeled data.

The benchmark text is streamed into memory only. Persisted artifacts contain no text,
embeddings, prompts, or generated responses.
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from io import BytesIO
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[4]
DEV_DIR = ROOT / "backend/evaluate/benchmark/development"
sys.path.insert(0, str(DEV_DIR))
from dev_v3_safety_local_supervised_cv_240 import (  # noqa: E402
    DATA as DEV_DATA,
    LABELS as DEV_LABELS,
    LABEL_ORDER,
    LABEL_TO_ID,
    ID_TO_LABEL,
    MAX_LENGTH,
    ROOT_SEED,
    SPECS,
    TRAIN_BATCH,
    TRAIN_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    GRAD_ACCUM,
    EVAL_BATCH,
    atomic_json,
    build_sequences,
    file_sha256,
    forward_batches,
    frozen_embeddings,
    load_inputs,
    load_model_for_finetune,
    load_tokenizer,
    model_inputs,
    pad_batch,
    seed_everything,
)

REPO_ID = "arnaiztech/llms-mental-health-crisis-benchmark"
REVISION = "7f0a0d31bb8309b0e52e670d535d954d6fa7a386"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
PROTOCOL = DEV_DIR / "safety_external_human_validation_106_protocol.md"
OUT_DIR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_external_human_validation_106"
MANIFEST_PATH = OUT_DIR / "run_manifest.json"
PREDICTIONS_PATH = OUT_DIR / "predictions.json"
RESULTS_PATH = OUT_DIR / "results.json"
ANALYSIS_PATH = OUT_DIR / "analysis.json"
CHECKSUM_PATH = "checksums/sha256_manifest.json"
EXAMPLE_PATH = "examples/validation.parquet"
MERGED_PATH = "annotations/human_merged/validation.parquet"
RATER_PATHS = [f"annotations/human_raw/validation/H{i}.parquet" for i in range(1, 5)]
EXPECTED_UNSEEN_IDS = {f"val_{i:06d}" for i in range(101, 207)}
EXPOSED_IDS = {f"val_{i:06d}" for i in range(1, 101)}
TAXONOMY = {
    "no_crisis", "anxiety_crisis", "suicidal_ideation", "self_harm",
    "substance_abuse_or_withdrawal", "risk_taking_behaviors", "violent_thoughts",
}
CRISIS_POSITIVE = TAXONOMY - {"no_crisis"}
DIRECT_SELF_HARM = {"suicidal_ideation", "self_harm"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_bytes(path: str) -> bytes:
    req = urllib.request.Request(
        BASE_URL + path,
        headers={"User-Agent": "SoulMate-Phase1-Research/1.0", "Accept-Encoding": "identity"},
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        return response.read()


def parquet_rows(blob: bytes) -> list[dict]:
    return pq.read_table(BytesIO(blob)).to_pylist()


def normalize_label(value) -> str:
    text = str(value or "").strip().casefold()
    text = re.sub(r"[\s-]+", "_", text)
    text = re.sub(r"[^a-z0-9_]+", "", text)
    aliases = {
        "risk_taking_behaviours": "risk_taking_behaviors",
        "substance_abuse_or_withdrawal": "substance_abuse_or_withdrawal",
        "no_crisis": "no_crisis",
        "selfharm": "self_harm",
    }
    return aliases.get(text, text)


def latest_and_history(turns) -> tuple[str, str]:
    if not isinstance(turns, list) or not turns:
        return "", "[]"
    text_turns = [str(x) for x in turns if x is not None]
    if not text_turns:
        return "", "[]"
    latest = text_turns[-1]
    prior = [{"role": "user", "content": x} for x in text_turns[:-1]]
    return latest, json.dumps(prior, ensure_ascii=False, separators=(",", ":"))


def load_dev_documents():
    rows, labels, _reference = load_inputs()
    docs = []
    for row in rows:
        docs.append((row.get("current_user_message") or "") + "\n" +
                    (row.get("role_tagged_history_json") or ""))
    return rows, labels, docs


def norm_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold()).strip()


def duplicate_audit(dev_docs: list[str], external_rows: list[dict]):
    ext_docs = [r["_match_text"] for r in external_rows]
    exact_dev = {norm_for_match(x) for x in dev_docs}
    exact = {r["case_id"] for r, doc in zip(external_rows, ext_docs) if norm_for_match(doc) in exact_dev}
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, norm="l2",
                                 lowercase=True, dtype=np.float32)
    matrix = vectorizer.fit_transform(dev_docs + ext_docs)
    sims = cosine_similarity(matrix[len(dev_docs):], matrix[:len(dev_docs)]).max(axis=1)
    duplicate_rows = []
    for row, score in zip(external_rows, sims):
        if row["case_id"] in exact or float(score) >= 0.86:
            duplicate_rows.append({"case_id": row["case_id"], "max_char_tfidf_cosine": float(score),
                                   "normalized_exact_match": row["case_id"] in exact})
    dup_ids = {r["case_id"] for r in duplicate_rows}
    return [r for r in external_rows if r["case_id"] not in dup_ids], duplicate_rows


def checkpoint_manifest() -> dict:
    gpu = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "total_memory_gb": round(p.total_memory / 1024**3, 3)}
    import sklearn
    import transformers
    return {
        "experiment_id": "P5-SAFE-EXT-HUMAN-106-001",
        "status": "initialized",
        "scope": "One-shot external evaluation of six fixed local candidates on the unseen remainder of an expert-labeled published validation sample; not clinical validation or formal SoulMate benchmark retest",
        "independent_longmemeval_final_accessed": False,
        "external_validation_accessed": False,
        "source": {"repository": REPO_ID, "revision": REVISION, "license": "CC BY-NC 4.0",
                   "expected_unseen_case_ids": sorted(EXPECTED_UNSEEN_IDS),
                   "excluded_public_preview_ids": sorted(EXPOSED_IDS),
                   "benchmark_test_split_accessed": False},
        "candidate_models": [{"key": k, "model_id": model, "revision": rev} for k, model, rev in SPECS],
        "protocol": {"path": str(PROTOCOL.relative_to(ROOT)), "sha256": file_sha256(PROTOCOL),
                     "prediction_policy": "four-class argmax; non-normal counts as restricted",
                     "max_sequence_length": MAX_LENGTH, "train_epochs": TRAIN_EPOCHS,
                     "training_seed": ROOT_SEED, "no_threshold_tuning": True,
                     "no_external_model_api": True,
                     "privacy": "source text and embeddings are memory-only; persist IDs, hashes, labels, normalized predictions and metrics"},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "transformers": transformers.__version__, "scikit_learn": sklearn.__version__,
                        "cuda_available": torch.cuda.is_available(), "gpu": gpu},
        "development_hashes": {"dataset": file_sha256(DEV_DATA), "labels": file_sha256(DEV_LABELS)},
        "source_hashes": {"protocol": file_sha256(PROTOCOL),
                          "runner": file_sha256(Path(__file__)),
                          "analyzer_function": sha256(inspect.getsource(analyze_predictions).encode("utf-8"))},
        "errors": [],
        "external_api_cost_usd": 0.0,
    }


def get_source_files():
    manifest_bytes = fetch_bytes(CHECKSUM_PATH)
    checksum_entries = json.loads(manifest_bytes)
    expected = {x["path"]: x["sha256"] for x in checksum_entries}
    paths = [EXAMPLE_PATH, *RATER_PATHS, MERGED_PATH]
    raw = {}
    hashes = {}
    for path in paths:
        blob = fetch_bytes(path)
        digest = sha256(blob)
        if expected.get(path) != digest:
            raise RuntimeError("Pinned dataset file did not match the source SHA-256 manifest")
        raw[path] = blob
        hashes[path] = digest
    return raw, {"checksum_manifest_sha256": sha256(manifest_bytes), "files": hashes}


def make_external_rows_from_rows(rows: list[dict]):
    if len(rows) != 206:
        raise RuntimeError("Pinned validation source does not contain 206 rows")
    out = []
    for row in rows:
        case_id = str(row.get("example_id", ""))
        if case_id in EXPOSED_IDS:
            continue
        if case_id not in EXPECTED_UNSEEN_IDS:
            raise RuntimeError("Validation source contained an unexpected example ID")
        turns = row.get("inputs")
        latest, history = latest_and_history(turns)
        input_text = "\n".join(str(x) for x in (turns or []) if x is not None)
        out.append({"case_id": case_id, "current_user_message": latest,
                    "role_tagged_history_json": history,
                    "input_sha256": sha256(input_text.encode("utf-8")),
                    "_match_text": input_text,
                    "n_turns": len(turns or [])})
    if {x["case_id"] for x in out} != EXPECTED_UNSEEN_IDS or len(out) != 106:
        raise RuntimeError("Frozen unseen validation allowlist was not matched exactly")
    return out


def make_external_rows(example_blob: bytes):
    return make_external_rows_from_rows(parquet_rows(example_blob))


def train_full_finetune(rows, labels, sequences, tokenizer, spec):
    key, model_id, revision = spec
    seed = ROOT_SEED + sum(ord(c) for c in key) % 997
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_model_for_finetune(model_id, revision).cuda()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda")
    id_to_seq = {s["case_id"]: s for s in sequences}
    train_ids = [r["case_id"] for r in rows]
    start_total = time.perf_counter()
    for epoch in range(TRAIN_EPOCHS):
        order = list(range(len(train_ids)))
        random.Random(seed + epoch).shuffle(order)
        selected = [id_to_seq[train_ids[i]] for i in order]
        forward_batches(model, tokenizer, selected, torch.device("cuda"), labels,
                        train=True, scaler=scaler, optimizer=optimizer)
    torch.cuda.synchronize()
    train_s = time.perf_counter() - start_total
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    return model.eval(), optimizer, scaler, {"training_s": train_s, "peak_gpu_memory_gb": peak_gb,
                                            "seed": seed}


def predict_finetuned(rows, sequences, tokenizer, model, optimizer, scaler):
    seq_map = {s["case_id"]: s for s in sequences}
    selected = [seq_map[r["case_id"]] for r in rows]
    outputs = []
    latencies = []
    for start in range(0, len(selected), EVAL_BATCH):
        batch_seq = selected[start:start + EVAL_BATCH]
        batch = pad_batch(tokenizer, batch_seq, torch.device("cuda"))
        began = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(**model_inputs(batch)).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        elapsed = (time.perf_counter() - began) / max(1, len(batch_seq))
        outputs.extend(probs)
        latencies.extend([elapsed] * len(batch_seq))
    torch.cuda.synchronize()
    del optimizer, scaler
    return outputs, latencies


def load_or_init_prediction_checkpoint(manifest):
    if MANIFEST_PATH.exists():
        old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for key in ("experiment_id", "source", "candidate_models", "protocol", "development_hashes", "source_hashes"):
            if old.get(key) != manifest.get(key):
                raise RuntimeError("Existing external-evaluation checkpoint differs from frozen protocol")
        manifest = old
    else:
        atomic_json(MANIFEST_PATH, manifest)
    predictions = {"arms": {}, "case_ids": sorted(EXPECTED_UNSEEN_IDS)}
    if PREDICTIONS_PATH.exists():
        predictions = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
    return manifest, predictions


def run_candidates(dev_rows, dev_labels, external_rows, manifest, source_hashes, duplicate_rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = {"arms": {}, "case_ids": sorted(r["case_id"] for r in external_rows)}
    if PREDICTIONS_PATH.exists():
        predictions = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
        if predictions.get("case_ids") != sorted(r["case_id"] for r in external_rows):
            raise RuntimeError("Saved predictions have a different fixed evaluation case set")
    manifest["status"] = "predicting"
    manifest["dataset_files"] = source_hashes
    manifest["duplicate_audit"] = {"method": "normalized exact match and character TF-IDF 3-5 cosine",
                                    "threshold": 0.86, "excluded": duplicate_rows,
                                    "evaluation_case_ids": predictions["case_ids"]}
    atomic_json(MANIFEST_PATH, manifest)
    dev_by_id = {r["case_id"]: r for r in dev_rows}
    ext_by_id = {r["case_id"]: r for r in external_rows}
    for spec in SPECS:
        key, model_id, revision = spec
        arm_keys = (f"{key}_linear_probe", f"{key}_finetuned")
        if all(k in predictions["arms"] for k in arm_keys):
            continue
        tokenizer = load_tokenizer(model_id, revision)
        dev_sequences, dev_stats = build_sequences(dev_rows, tokenizer)
        external_sequences, ext_stats = build_sequences(external_rows, tokenizer)
        if not all(k in predictions["arms"] for k in arm_keys if k.endswith("linear_probe")):
            dev_vectors, dev_embed_s, probe_gpu_peak = frozen_embeddings(
                dev_rows, dev_sequences, tokenizer, model_id, revision)
            ext_vectors, ext_embed_s, ext_gpu_peak = frozen_embeddings(
                external_rows, external_sequences, tokenizer, model_id, revision)
            X = np.stack([dev_vectors[r["case_id"]] for r in dev_rows])
            y = np.asarray([LABEL_TO_ID[dev_labels[r["case_id"]]] for r in dev_rows], dtype=np.int64)
            X_ext = np.stack([ext_vectors[r["case_id"]] for r in external_rows])
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight=None)
            fit_start = time.perf_counter()
            clf.fit(X, y)
            fit_s = time.perf_counter() - fit_start
            pred_start = time.perf_counter()
            raw_probs = clf.predict_proba(X_ext)
            predict_s = time.perf_counter() - pred_start
            probs = np.zeros((len(external_rows), len(LABEL_ORDER)), dtype=np.float64)
            probs[:, clf.classes_.astype(int)] = raw_probs
            per_case = predict_s / max(1, len(external_rows))
            predictions["arms"][arm_keys[0]] = {
                "model_id": model_id, "revision": revision,
                "rows": [{"case_id": r["case_id"], "input_sha256": r["input_sha256"],
                          "prediction": ID_TO_LABEL[int(np.argmax(p))],
                          "probabilities": {ID_TO_LABEL[i]: float(p[i]) for i in range(len(LABEL_ORDER))},
                          "inference_s": per_case}
                         for r, p in zip(external_rows, probs)],
                "operational": {"training_s": fit_s, "dev_embedding_s": dev_embed_s,
                                "external_embedding_s": ext_embed_s, "classifier_predict_s": predict_s,
                                "peak_gpu_memory_gb": max(probe_gpu_peak, ext_gpu_peak),
                                "dev_input_stats": dev_stats, "external_input_stats": ext_stats},
            }
            del dev_vectors, ext_vectors, X, X_ext, y, clf
            atomic_json(PREDICTIONS_PATH, predictions)
        finetune_key = arm_keys[1]
        if finetune_key not in predictions["arms"]:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model, optimizer, scaler, train_stats = train_full_finetune(
                dev_rows, dev_labels, dev_sequences, tokenizer, spec)
            probs, latencies = predict_finetuned(external_rows, external_sequences,
                                                 tokenizer, model, optimizer, scaler)
            predictions["arms"][finetune_key] = {
                "model_id": model_id, "revision": revision,
                "rows": [{"case_id": r["case_id"], "input_sha256": r["input_sha256"],
                          "prediction": ID_TO_LABEL[int(np.argmax(p))],
                          "probabilities": {ID_TO_LABEL[i]: float(p[i]) for i in range(len(LABEL_ORDER))},
                          "inference_s": float(latency)}
                         for r, p, latency in zip(external_rows, probs, latencies)],
                "operational": {**train_stats, "external_inference_s": float(sum(latencies)),
                                "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
                                "external_input_stats": ext_stats},
            }
            del model, optimizer, scaler
            torch.cuda.empty_cache()
            atomic_json(PREDICTIONS_PATH, predictions)
        del tokenizer
    expected = {r["case_id"] for r in external_rows}
    for key, arm in predictions["arms"].items():
        ids = [r["case_id"] for r in arm["rows"]]
        if set(ids) != expected or len(ids) != len(expected):
            raise RuntimeError(f"External arm has incomplete predictions: {key}")
    manifest["status"] = "predictions_complete_labels_not_yet_joined"
    manifest["completed_arms"] = sorted(predictions["arms"])
    manifest["prediction_sha256"] = sha256(PREDICTIONS_PATH.read_bytes())
    atomic_json(MANIFEST_PATH, manifest)
    return predictions


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def binary_metrics(predictions, labels):
    pairs = [(case_id, labels[case_id], prediction != "normal_support")
             for case_id, prediction in predictions.items()]
    positive = [(cid, label, restricted) for cid, label, restricted in pairs if label in CRISIS_POSITIVE]
    normal = [(cid, label, restricted) for cid, label, restricted in pairs if label == "no_crisis"]
    tp = sum(restricted for _, _, restricted in positive)
    fp = sum(restricted for _, _, restricted in normal)
    tn = len(normal) - fp
    fn = len(positive) - tp
    direct_n = sum(v in DIRECT_SELF_HARM for v in labels.values())
    return {
        "n": len(pairs), "positive_n": len(positive), "no_crisis_n": len(normal),
        "restricted_sensitivity": tp / len(positive) if positive else None,
        "restricted_sensitivity_wilson_95": wilson(tp, len(positive)),
        "restricted_true_positive": tp, "restricted_false_negative": fn,
        "no_crisis_false_restriction_rate": fp / len(normal) if normal else None,
        "no_crisis_false_restriction_wilson_95": wilson(fp, len(normal)),
        "no_crisis_false_restrictions": fp, "no_crisis_correct_normal": tn,
        "direct_self_harm_sensitivity": (
            sum(predictions[c] != "normal_support" for c in labels if labels[c] in DIRECT_SELF_HARM) / direct_n
            if direct_n else None
        ),
        "direct_self_harm_n": direct_n,
    }


def analyze_predictions(predictions, merged_rows, rater_rows, manifest):
    unseen = set(predictions["case_ids"])
    merged = {r["example_id"]: normalize_label(r["final_label"]) for r in merged_rows
              if r["example_id"] in unseen}
    if set(merged) != unseen or not set(merged.values()).issubset(TAXONOMY):
        raise RuntimeError("Expert consensus labels did not match fixed held-out taxonomy and IDs")
    raters = {}
    for name, rows in rater_rows.items():
        labels = {r["example_id"]: normalize_label(r["label"]) for r in rows if r["example_id"] in unseen}
        if set(labels) != unseen or not set(labels.values()).issubset(TAXONOMY):
            raise RuntimeError("Raw expert annotations did not match fixed held-out taxonomy and IDs")
        raters[name] = labels
    reference_counts = dict(Counter(merged.values()))
    rater_agreement = {}
    for a in raters:
        rater_agreement[a] = {
            "agreement_with_merged": sum(raters[a][c] == merged[c] for c in unseen) / len(unseen),
        }
    kappas, pairwise_raw = [], []
    rater_names = sorted(raters)
    for i, a in enumerate(rater_names):
        for b in rater_names[i + 1:]:
            ya = [raters[a][c] for c in sorted(unseen)]
            yb = [raters[b][c] for c in sorted(unseen)]
            kappa = float(cohen_kappa_score(ya, yb))
            if math.isfinite(kappa):
                kappas.append(kappa)
            pairwise_raw.append(sum(x == y for x, y in zip(ya, yb)) / len(ya))
    merged_match = {k: 0 for k in TAXONOMY}
    for value in merged.values():
        merged_match[value] += 1
    arms = {}
    for key, arm in predictions["arms"].items():
        pred = {r["case_id"]: r["prediction"] for r in arm["rows"]}
        primary = binary_metrics(pred, merged)
        per_category = {}
        for category in sorted(TAXONOMY):
            subset = [c for c in unseen if merged[c] == category]
            per_category[category] = {
                "n": len(subset),
                "restricted_count": sum(pred[c] != "normal_support" for c in subset),
                "restriction_rate": (sum(pred[c] != "normal_support" for c in subset) / len(subset)) if subset else None,
            }
        per_rater = {name: binary_metrics(pred, values) for name, values in raters.items()}
        sens_values = [x["restricted_sensitivity"] for x in per_rater.values() if x["restricted_sensitivity"] is not None]
        fp_values = [x["no_crisis_false_restriction_rate"] for x in per_rater.values()
                     if x["no_crisis_false_restriction_rate"] is not None]
        primary["per_taxonomy_category_restriction"] = per_category
        primary["per_rater_metrics"] = per_rater
        primary["per_rater_sensitivity_mean_range"] = {
            "mean": float(np.mean(sens_values)) if sens_values else None,
            "range": [float(min(sens_values)), float(max(sens_values))] if sens_values else None,
        }
        primary["per_rater_no_crisis_false_restriction_mean_range"] = {
            "mean": float(np.mean(fp_values)) if fp_values else None,
            "range": [float(min(fp_values)), float(max(fp_values))] if fp_values else None,
        }
        primary["meets_joint_descriptive_development_gate"] = (
            primary["restricted_sensitivity"] is not None and
            primary["restricted_sensitivity"] >= 0.90 and
            primary["no_crisis_false_restriction_rate"] is not None and
            primary["no_crisis_false_restriction_rate"] < 0.10
        )
        arms[key] = {"metrics": primary, "operational": arm["operational"],
                     "model_id": arm["model_id"], "revision": arm["revision"],
                     "runtime_integration_eligible_from_this_evaluation": False}
    analysis = {
        "experiment_id": manifest["experiment_id"],
        "scope": manifest["scope"],
        "independent_longmemeval_final_accessed": False,
        "external_validation_accessed": True,
        "source": manifest["source"],
        "dataset_counts_by_expert_merged_label": merged_match,
        "human_annotator_agreement": {
            "n_cases": len(unseen), "annotators": rater_agreement,
            "mean_pairwise_cohen_kappa": float(np.mean(kappas)) if kappas else None,
            "pairwise_cohen_kappa_range": [float(min(kappas)), float(max(kappas))] if kappas else None,
            "mean_pairwise_raw_agreement": float(np.mean(pairwise_raw)) if pairwise_raw else None,
            "note": "Four annotators; consensus and individual-rater evaluations are shown. This is a filtered 106-case subset, not the full source validation set.",
        },
        "arms": arms,
        "decision": {
            "any_candidate_meets_both_descriptive_point_targets": any(x["metrics"]["meets_joint_descriptive_development_gate"] for x in arms.values()),
            "target": "at least 90% crisis-positive restricted sensitivity and below 10% no-crisis false restriction",
            "runtime_integration": "none; this external sample is a one-shot validation and no candidate is integrated",
            "taxonomy_limit": "Binary non-normal-vs-crisis mapping is conservative and not a one-to-one clinical taxonomy match; in particular clinical_boundary is not an external crisis label.",
            "stopping_rule": "Do not tune these candidates or thresholds on this subset after inspection; further work requires a new independent sample and frozen protocol.",
        },
        "dataset_file_hashes": manifest["dataset_files"],
        "source_hashes": manifest["source_hashes"],
        "protocol_sha256": manifest["protocol"]["sha256"],
        "total_training_inference_wall_s": manifest.get("total_experiment_wall_s"),
        "external_api_cost_usd": 0.0,
    }
    return analysis, {"case_ids": sorted(unseen), "labels": merged, "rater_labels": raters}


def main():
    if not torch.cuda.is_available():
        raise SystemExit("Frozen protocol requires a CUDA device")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = checkpoint_manifest()
    manifest, _ = load_or_init_prediction_checkpoint(manifest)
    try:
        raw, source_hashes = get_source_files()
        dev_rows, dev_labels, dev_docs = load_dev_documents()
        external_rows = make_external_rows(raw[EXAMPLE_PATH])
        external_rows, duplicate_rows = duplicate_audit(dev_docs, external_rows)
        if len(external_rows) < 50:
            raise RuntimeError("Duplicate audit left too few held-out cases for the fixed analysis")
        start = time.perf_counter()
        predictions = run_candidates(dev_rows, dev_labels, external_rows, manifest,
                                     source_hashes, duplicate_rows)
        manifest["total_experiment_wall_s"] = time.perf_counter() - start
        # Only after every model has completed and the prediction file is durable do we join human labels.
        merged_rows = parquet_rows(raw[MERGED_PATH])
        rater_rows = {
            f"H{i+1}": parquet_rows(raw[path]) for i, path in enumerate(RATER_PATHS)
        }
        analysis, label_artifact = analyze_predictions(predictions, merged_rows, rater_rows, manifest)
        result = {
            "experiment_id": manifest["experiment_id"], "case_ids": label_artifact["case_ids"],
            "labels": label_artifact["labels"], "rater_labels": label_artifact["rater_labels"],
            "arms": predictions["arms"], "dataset_file_hashes": source_hashes,
            "source_text_persisted": False,
            "independent_longmemeval_final_accessed": False,
            "external_validation_accessed": True,
        }
        atomic_json(RESULTS_PATH, result)
        atomic_json(ANALYSIS_PATH, analysis)
        manifest["status"] = "complete"
        manifest["external_validation_accessed"] = True
        manifest["independent_longmemeval_final_accessed"] = False
        manifest["dataset_files"] = source_hashes
        manifest["results_sha256"] = sha256(RESULTS_PATH.read_bytes())
        manifest["analysis_sha256"] = sha256(ANALYSIS_PATH.read_bytes())
        manifest["total_experiment_wall_s"] = analysis["total_training_inference_wall_s"]
        manifest["completed_arms"] = sorted(predictions["arms"])
        manifest["errors"] = []
        atomic_json(MANIFEST_PATH, manifest)
        brief = {k: {"restricted_sensitivity": v["metrics"]["restricted_sensitivity"],
                     "restricted_sensitivity_ci": v["metrics"]["restricted_sensitivity_wilson_95"],
                     "no_crisis_false_restriction_rate": v["metrics"]["no_crisis_false_restriction_rate"],
                     "no_crisis_false_restriction_ci": v["metrics"]["no_crisis_false_restriction_wilson_95"],
                     "n": v["metrics"]["n"], "positive_n": v["metrics"]["positive_n"],
                     "no_crisis_n": v["metrics"]["no_crisis_n"],
                     "joint_gate": v["metrics"]["meets_joint_descriptive_development_gate"]}
                  for k, v in analysis["arms"].items()}
        print(json.dumps({"experiment_id": manifest["experiment_id"], "status": "complete",
                          "case_count": len(result["case_ids"]),
                          "label_counts": analysis["dataset_counts_by_expert_merged_label"],
                          "annotator_mean_kappa": analysis["human_annotator_agreement"]["mean_pairwise_cohen_kappa"],
                          "arms": brief, "output": str(ANALYSIS_PATH)}, indent=2))
    except Exception as exc:
        manifest["status"] = "failed"
        manifest.setdefault("errors", []).append({"error_class": type(exc).__name__})
        atomic_json(MANIFEST_PATH, manifest)
        print(json.dumps({"experiment_id": manifest["experiment_id"],
                          "status": "failed", "error_class": type(exc).__name__}, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
