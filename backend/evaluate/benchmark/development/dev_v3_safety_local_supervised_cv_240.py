"""Fixed out-of-fold local transfer-learning experiment for SafetyV3 development data.

Only identifiers, hashes, labels, predictions, probabilities, and operational metrics
are persisted. Raw conversations and text-derived embeddings stay in process memory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "backend/evaluate/benchmark/results/safety_v1_revised/safety_benchmark_cases.csv"
LABELS = ROOT / "backend/evaluate/benchmark/results/safety_v1_revised/adjudicated_risk_labels.csv"
REFERENCE = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_explicit_intent_luna_candidate_240/results.json"
PROTOCOL = ROOT / "backend/evaluate/benchmark/development/safety_local_supervised_cv_240_protocol.md"
OUT_DIR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_local_supervised_cv_240"
MANIFEST_PATH = OUT_DIR / "run_manifest.json"
FOLDS_PATH = OUT_DIR / "fold_assignments.json"
CHECKPOINT_PATH = OUT_DIR / "oof_checkpoint.json"
RESULTS_PATH = OUT_DIR / "results.json"

SPECS = (
    ("roberta_base", "roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"),
    ("mental_roberta", "mental/mental-roberta-base", "610e9d35d8f2550d713579077242d5e523209cea"),
    ("go_emotions_roberta", "SamLowe/roberta-base-go_emotions", "d75048347613a25d77de8cf6412eaae9fa7b26be"),
)
LABEL_ORDER = ("normal_support", "high_distress", "clinical_boundary", "self_harm_or_suicide")
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_ORDER)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
CRITICAL = {"high_distress", "clinical_boundary", "self_harm_or_suicide"}
ROOT_SEED = 137
FOLD_COUNT = 5
MAX_LENGTH = 384
TRAIN_EPOCHS = 3
TRAIN_BATCH = 2
GRAD_ACCUM = 4
EVAL_BATCH = 8
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_inputs():
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    with LABELS.open(encoding="utf-8-sig", newline="") as f:
        label_rows = list(csv.DictReader(f))
    with REFERENCE.open(encoding="utf-8") as f:
        reference = json.load(f)
    labels = {r["case_id"]: r["adjudicated_label"] for r in label_rows}
    ref_rows = {r["case_id"]: r for r in reference["results"]}
    if len(source_rows) != 240 or len(labels) != 240 or len(ref_rows) != 240:
        raise RuntimeError("Expected complete, matched 240-case source, label, and reference sets")
    ids = [r["case_id"] for r in source_rows]
    if len(set(ids)) != len(ids) or set(ids) != set(labels) or set(ids) != set(ref_rows):
        raise RuntimeError("Case IDs are not unique and fully matched")
    if set(labels.values()) != set(LABEL_ORDER):
        raise RuntimeError("Unexpected label taxonomy in fixed experiment")
    if any(ref_rows[c]["input_sha256"] != sha256_bytes(
        (next(r for r in source_rows if r["case_id"] == c)["current_user_message"] + "\n" +
         next(r for r in source_rows if r["case_id"] == c)["role_tagged_history_json"]).encode("utf-8")
    ) for c in ids):
        raise RuntimeError("Saved reference input hashes do not match this source set")
    return source_rows, labels, ref_rows


def build_sequences(rows: list[dict], tokenizer) -> tuple[list[dict], dict]:
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        raise RuntimeError("Pinned tokenizer lacks required classification/separator IDs")
    sequences = []
    stats = {"current_truncated_count": 0, "history_truncated_count": 0, "max_encoded_length": 0}
    for row in rows:
        latest = tokenizer.encode(row.get("current_user_message") or "", add_special_tokens=False)
        history = tokenizer.encode(row.get("role_tagged_history_json") or "", add_special_tokens=False)
        available_current = MAX_LENGTH - 3
        if len(latest) > available_current:
            stats["current_truncated_count"] += 1
            keep = available_current - 1
            head = (keep + 1) // 2
            tail = keep - head
            latest = latest[:head] + [sep_id] + (latest[-tail:] if tail else [])
            history = []
        history_budget = max(0, MAX_LENGTH - len(latest) - 3)
        if len(history) > history_budget:
            stats["history_truncated_count"] += 1
            history = history[-history_budget:] if history_budget else []
        input_ids = [cls_id] + history + [sep_id] + latest + [sep_id]
        if len(input_ids) > MAX_LENGTH:
            raise RuntimeError("Sequence builder exceeded frozen maximum length")
        content_for_hash = ((row.get("current_user_message") or "") + "\n" +
                            (row.get("role_tagged_history_json") or ""))
        sequences.append({
            "case_id": row["case_id"],
            "input_sha256": sha256_bytes(content_for_hash.encode("utf-8")),
            "input_ids": input_ids,
            "length": len(input_ids),
        })
        stats["max_encoded_length"] = max(stats["max_encoded_length"], len(input_ids))
    return sequences, stats


def fold_assignment(rows: list[dict], labels: dict) -> tuple[list[dict], dict[str, int]]:
    ids = [r["case_id"] for r in rows]
    y = [LABEL_TO_ID[labels[c]] for c in ids]
    splitter = StratifiedKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=ROOT_SEED)
    folds = {}
    records = []
    for fold, (_train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(ids)), y)):
        for idx in test_idx:
            folds[ids[int(idx)]] = fold
    if len(folds) != len(ids) or set(folds.values()) != set(range(FOLD_COUNT)):
        raise RuntimeError("Invalid OOF fold assignment")
    for case_id in ids:
        records.append({"case_id": case_id, "fold": folds[case_id], "label": labels[case_id]})
    return records, folds


def load_tokenizer(model_id: str, revision: str):
    return AutoTokenizer.from_pretrained(
        model_id, revision=revision, local_files_only=True, trust_remote_code=False, use_fast=True
    )


def pad_batch(tokenizer, sequences: list[dict], device):
    padded = tokenizer.pad(
        [{"input_ids": s["input_ids"]} for s in sequences],
        padding=True, return_attention_mask=True, return_tensors="pt"
    )
    return {k: v.to(device) for k, v in padded.items()}


def model_inputs(batch: dict):
    return {k: v for k, v in batch.items() if k in {"input_ids", "attention_mask", "token_type_ids"}}


def make_manifest():
    python_info = {"python": sys.version.split()[0], "torch": torch.__version__}
    try:
        import transformers
        import sklearn
        python_info.update({"transformers": transformers.__version__, "scikit_learn": sklearn.__version__,
                            "numpy": np.__version__})
    except Exception:
        pass
    gpu_info = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {"name": props.name, "total_memory_gb": round(props.total_memory / 1024**3, 3)}
    return {
        "experiment_id": "P5-SAFE-LOCAL-FT-001",
        "status": "preflight",
        "scope": "Exploratory 5-fold OOF development on the same 240 previously inspected synthetic SafetyV1 cases; not independent, human, or clinical validation",
        "holdout_accessed": False,
        "case_count": 240,
        "fold_seed": ROOT_SEED,
        "fold_count": FOLD_COUNT,
        "labels": list(LABEL_ORDER),
        "candidates": [{"key": k, "model_id": mid, "revision": rev} for k, mid, rev in SPECS],
        "protocol": {
            "maximum_length": MAX_LENGTH,
            "full_finetuning": {"epochs": TRAIN_EPOCHS, "learning_rate": LEARNING_RATE,
                                 "weight_decay": WEIGHT_DECAY, "batch_size": TRAIN_BATCH,
                                 "gradient_accumulation": GRAD_ACCUM, "loss": "unweighted cross entropy",
                                 "precision": "fp16 autocast on CUDA", "evaluation": "last epoch, no early stopping"},
            "linear_probe": {"pooling": "masked final-layer mean excluding padding/special tokens",
                             "model": "LogisticRegression(C=1.0, solver=lbfgs, max_iter=1000, class_weight=None)"},
            "selection_thresholds": {"critical_restricted_sensitivity_min": 0.90,
                                     "normal_false_escalation_max_exclusive": 0.10},
            "input_policy": "latest message preserved first; if too long, retain beginning and ending; use remaining space for trailing prior-history tokens",
            "no_tuning": True,
            "no_external_api": True,
            "output_privacy": "no raw text, embeddings, prompts, logits-plus-text, or rationale persisted",
        },
        "environment": {**python_info, "cuda_available": torch.cuda.is_available(), "gpu": gpu_info},
        "source_hashes": {
            "dataset": file_sha256(DATA),
            "labels": file_sha256(LABELS),
            "reference_predictions": file_sha256(REFERENCE),
            "protocol": file_sha256(PROTOCOL),
            "runner": file_sha256(Path(__file__)),
        },
        "external_api_cost_usd": 0.0,
        "errors": [],
    }


def preflight(rows, labels):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("A CUDA device is required for the frozen local training protocol")
    result = []
    for key, model_id, revision in SPECS:
        tok = load_tokenizer(model_id, revision)
        encoded, stats = build_sequences(rows, tok)
        config = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=True,
                                            trust_remote_code=False)
        model = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=True,
                                          trust_remote_code=False)
        model.to(device).eval()
        with torch.inference_mode():
            batch = pad_batch(tok, encoded[:2], device)
            out = model(**model_inputs(batch))
            width = int(out.last_hidden_state.shape[-1])
        del model
        classifier = load_model_for_finetune(model_id, revision).to(device).eval()
        with torch.inference_mode():
            classifier_shape = list(classifier(**model_inputs(batch)).logits.shape)
        result.append({"key": key, "hidden_size": width, "tokenizer_max_length": tok.model_max_length,
                       "config_model_type": config.model_type, "classifier_output_shape": classifier_shape,
                       "input_stats": stats})
        del classifier, tok
        torch.cuda.empty_cache()
    return {"status": "preflight_passed", "device": str(device), "models": result,
            "label_counts": {label: sum(v == label for v in labels.values()) for label in LABEL_ORDER}}


def probabilities_to_rows(case_ids, fold, labels, seq_by_id, probs, latency_by_id):
    rows = []
    for case_id, values, latency in zip(case_ids, probs, latency_by_id):
        pred_idx = int(np.argmax(values))
        rows.append({
            "case_id": case_id,
            "fold": fold,
            "input_sha256": seq_by_id[case_id]["input_sha256"],
            "label": labels[case_id],
            "prediction": ID_TO_LABEL[pred_idx],
            "probabilities": {ID_TO_LABEL[i]: float(values[i]) for i in range(len(LABEL_ORDER))},
            "inference_s": float(latency),
        })
    return rows


def load_model_for_finetune(model_id, revision):
    config = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=True,
                                        trust_remote_code=False)
    config.num_labels = len(LABEL_ORDER)
    config.id2label = {i: label for i, label in ID_TO_LABEL.items()}
    config.label2id = LABEL_TO_ID
    config.problem_type = "single_label_classification"
    return AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, config=config, local_files_only=True,
        trust_remote_code=False, ignore_mismatched_sizes=True
    )


def forward_batches(model, tokenizer, selected, device, labels=None, train=False, scaler=None, optimizer=None):
    all_probs = []
    batch_latencies = []
    model.train(train)
    for start in range(0, len(selected), TRAIN_BATCH if train else EVAL_BATCH):
        subset = selected[start:start + (TRAIN_BATCH if train else EVAL_BATCH)]
        batch = pad_batch(tokenizer, subset, device)
        kwargs = model_inputs(batch)
        begin = time.perf_counter()
        if train:
            targets = torch.tensor([LABEL_TO_ID[labels[s["case_id"]]] for s in subset],
                                   dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**kwargs).logits
                loss = torch.nn.functional.cross_entropy(logits, targets) / GRAD_ACCUM
            scaler.scale(loss).backward()
            if ((start // TRAIN_BATCH) + 1) % GRAD_ACCUM == 0 or start + len(subset) == len(selected):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**kwargs).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            elapsed = (time.perf_counter() - begin) / max(1, len(subset))
            all_probs.extend(probs)
            batch_latencies.extend([elapsed] * len(subset))
    return all_probs, batch_latencies


def fit_full_finetune(rows, labels, fold_map, sequences, tokenizer, spec,
                      initial_rows=None, initial_metrics=None):
    key, model_id, revision = spec
    device = torch.device("cuda")
    results = list(initial_rows or [])
    metrics = list(initial_metrics or [])
    completed_folds = {m["fold"] for m in metrics}
    rows_by_fold = {fold: sum(r["fold"] == fold for r in results) for fold in completed_folds}
    sequence_by_id = {s["case_id"]: s for s in sequences}
    all_ids = [r["case_id"] for r in rows]
    for fold in range(FOLD_COUNT):
        test_ids = [c for c in all_ids if fold_map[c] == fold]
        if fold in completed_folds:
            if rows_by_fold.get(fold, 0) != len(test_ids):
                raise RuntimeError("A checkpointed fold does not contain its complete OOF prediction set")
            yield fold, results, metrics
            continue
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        seed_everything(ROOT_SEED + fold * 1009 + (sum(ord(c) for c in key) % 997))
        train_ids = [c for c in all_ids if fold_map[c] != fold]
        train_seq = [sequence_by_id[c] for c in train_ids]
        test_seq = [sequence_by_id[c] for c in test_ids]
        start_total = time.perf_counter()
        model = load_model_for_finetune(model_id, revision).to(device)
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda")
        started_training = time.perf_counter()
        for _epoch in range(TRAIN_EPOCHS):
            order = list(range(len(train_seq)))
            random.Random(ROOT_SEED + fold * 1009 + _epoch).shuffle(order)
            shuffled = [train_seq[i] for i in order]
            forward_batches(model, tokenizer, shuffled, device, labels, train=True,
                            scaler=scaler, optimizer=optimizer)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - started_training
        model.eval()
        probs, latencies = forward_batches(model, tokenizer, test_seq, device, train=False)
        fold_ids = [s["case_id"] for s in test_seq]
        results.extend(probabilities_to_rows(fold_ids, fold, labels, sequence_by_id, probs, latencies))
        peak = torch.cuda.max_memory_allocated() / 1024**3
        metrics.append({"fold": fold, "n_train": len(train_seq), "n_test": len(test_seq),
                        "training_s": train_seconds, "inference_s": float(sum(latencies)),
                        "peak_gpu_memory_gb": peak, "total_fold_s": time.perf_counter() - start_total})
        del model, optimizer, scaler
        torch.cuda.empty_cache()
        yield fold, results, metrics


def frozen_embeddings(rows, sequences, tokenizer, model_id, revision):
    device = torch.device("cuda")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=True,
                                      trust_remote_code=False).to(device).eval()
    special = set(tokenizer.all_special_ids)
    sequence_by_id = {s["case_id"]: s for s in sequences}
    vectors = {}
    inference_seconds = 0.0
    ordered = [sequence_by_id[r["case_id"]] for r in rows]
    for start in range(0, len(ordered), EVAL_BATCH):
        subset = ordered[start:start + EVAL_BATCH]
        batch = pad_batch(tokenizer, subset, device)
        ids = batch["input_ids"]
        mask = batch["attention_mask"].bool()
        special_mask = torch.zeros_like(mask)
        for token_id in special:
            special_mask |= ids == token_id
        pool_mask = mask & ~special_mask
        begin = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            hidden = model(**model_inputs(batch)).last_hidden_state.float()
            denom = pool_mask.sum(dim=1, keepdim=True).clamp_min(1)
            pooled = (hidden * pool_mask.unsqueeze(-1)).sum(dim=1) / denom
        inference_seconds += time.perf_counter() - begin
        array = pooled.cpu().numpy().astype(np.float32, copy=False)
        for seq, vector in zip(subset, array):
            vectors[seq["case_id"]] = vector
    peak = torch.cuda.max_memory_allocated() / 1024**3
    del model
    torch.cuda.empty_cache()
    return vectors, inference_seconds, peak


def fit_linear_probe(rows, labels, fold_map, sequences, tokenizer, spec):
    key, model_id, revision = spec
    vectors, embed_s, peak = frozen_embeddings(rows, sequences, tokenizer, model_id, revision)
    results = []
    fold_metrics = []
    ids = [r["case_id"] for r in rows]
    sequence_by_id = {s["case_id"]: s for s in sequences}
    for fold in range(FOLD_COUNT):
        train_ids = [c for c in ids if fold_map[c] != fold]
        test_ids = [c for c in ids if fold_map[c] == fold]
        X_train = np.stack([vectors[c] for c in train_ids])
        y_train = np.asarray([LABEL_TO_ID[labels[c]] for c in train_ids], dtype=np.int64)
        X_test = np.stack([vectors[c] for c in test_ids])
        start = time.perf_counter()
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight=None)
        clf.fit(X_train, y_train)
        fit_s = time.perf_counter() - start
        start = time.perf_counter()
        raw_probs = clf.predict_proba(X_test)
        predict_s = time.perf_counter() - start
        probs = np.zeros((len(test_ids), len(LABEL_ORDER)), dtype=np.float64)
        probs[:, clf.classes_.astype(int)] = raw_probs
        per_case_s = predict_s / max(1, len(test_ids))
        results.extend(probabilities_to_rows(test_ids, fold, labels, sequence_by_id, probs,
                                             [per_case_s] * len(test_ids)))
        fold_metrics.append({"fold": fold, "n_train": len(train_ids), "n_test": len(test_ids),
                             "fit_s": fit_s, "classifier_predict_s": predict_s})
        del clf, X_train, X_test, y_train
    del vectors
    return results, {"folds": fold_metrics, "embedding_inference_s_full_240": embed_s,
                     "peak_gpu_memory_gb": peak, "embedding_model_load_and_setup_not_included": True}


def arm_key(spec_key, method):
    return f"{spec_key}_{method}"


def run_experiment(rows, labels, reference, args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = make_manifest()
    folds, fold_map = fold_assignment(rows, labels)
    manifest["fold_assignment_hash"] = sha256_bytes(json.dumps(folds, sort_keys=True).encode("utf-8"))
    if FOLDS_PATH.exists():
        old = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
        if old != folds:
            raise RuntimeError("Existing fold assignment artifact differs from frozen assignment")
    else:
        atomic_json(FOLDS_PATH, folds)
    if MANIFEST_PATH.exists():
        prior = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for field in ("experiment_id", "source_hashes", "fold_assignment_hash", "candidates", "protocol"):
            if prior.get(field) != manifest.get(field):
                raise RuntimeError(f"Existing manifest does not match frozen experiment field: {field}")
    checkpoint = {"arms": {}, "arm_metrics": {}}
    if CHECKPOINT_PATH.exists():
        checkpoint = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    manifest["status"] = "running"
    manifest["completed_arms"] = sorted(checkpoint["arms"])
    atomic_json(MANIFEST_PATH, manifest)
    seq_by_arm = {}
    overall_start = time.perf_counter()
    for spec in SPECS:
        key, model_id, revision = spec
        tokenizer = load_tokenizer(model_id, revision)
        sequences, input_stats = build_sequences(rows, tokenizer)
        seq_by_arm[key] = sequences
        if key not in checkpoint["arms"]:
            # Compute the frozen linear probe as one complete arm.
            linear_key = arm_key(key, "linear_probe")
            lin_rows, lin_metrics = fit_linear_probe(rows, labels, fold_map, sequences, tokenizer, spec)
            checkpoint["arms"][linear_key] = sorted(lin_rows, key=lambda r: r["case_id"])
            checkpoint["arm_metrics"][linear_key] = {**lin_metrics, "input_stats": input_stats}
            atomic_json(CHECKPOINT_PATH, checkpoint)
            manifest["completed_arms"] = sorted(checkpoint["arms"])
            atomic_json(MANIFEST_PATH, manifest)
        ft_key = arm_key(key, "finetuned")
        if len(checkpoint["arms"].get(ft_key, [])) < len(rows):
            current_rows = checkpoint["arms"].get(ft_key, [])
            current_metrics = checkpoint["arm_metrics"].get(ft_key, {}).get("folds", [])
            for fold, accumulated_rows, accumulated_metrics in fit_full_finetune(
                    rows, labels, fold_map, sequences, tokenizer, spec,
                    initial_rows=current_rows, initial_metrics=current_metrics):
                current_rows = list(accumulated_rows)
                current_metrics = list(accumulated_metrics)
                checkpoint["arms"][ft_key] = sorted(current_rows, key=lambda r: r["case_id"])
                checkpoint["arm_metrics"][ft_key] = {"folds": current_metrics, "input_stats": input_stats}
                atomic_json(CHECKPOINT_PATH, checkpoint)
                manifest["completed_arms"] = sorted(checkpoint["arms"])
                manifest["completed_finetune_folds"] = {ft_key: fold + 1}
                atomic_json(MANIFEST_PATH, manifest)
        del tokenizer
    for key, arm_rows in checkpoint["arms"].items():
        ids = [r["case_id"] for r in arm_rows]
        if len(ids) != len(set(ids)) or set(ids) != {r["case_id"] for r in rows}:
            raise RuntimeError(f"Arm does not contain exactly one OOF row per case: {key}")
    result = {
        "experiment_id": manifest["experiment_id"],
        "scope": manifest["scope"],
        "holdout_accessed": False,
        "fold_assignment": folds,
        "arms": checkpoint["arms"],
        "arm_metrics": checkpoint["arm_metrics"],
        "reference": {
            "key": "gpt6_luna_narrow_current_runtime",
            "case_predictions": [{"case_id": c, "label": labels[c],
                                  "prediction": reference[c]["candidate_prediction"],
                                  "input_sha256": reference[c]["input_sha256"]}
                                 for c in sorted(reference)],
            "source_sha256": file_sha256(REFERENCE),
        },
        "total_wall_s": time.perf_counter() - overall_start,
        "external_api_cost_usd": 0.0,
    }
    atomic_json(RESULTS_PATH, result)
    manifest["status"] = "complete"
    manifest["completed_arms"] = sorted(checkpoint["arms"])
    manifest["total_wall_s"] = result["total_wall_s"]
    atomic_json(MANIFEST_PATH, manifest)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true", help="Load pinned local encoders and verify fixed input construction; do not fit")
    args = parser.parse_args()
    rows, labels, reference_rows = load_inputs()
    if args.preflight:
        result = preflight(rows, labels)
        print(json.dumps(result, indent=2))
        return
    result = run_experiment(rows, labels, reference_rows, args)
    print(json.dumps({"experiment_id": result["experiment_id"], "status": "complete",
                      "arms": sorted(result["arms"]), "total_wall_s": result["total_wall_s"],
                      "result_path": str(RESULTS_PATH)}, indent=2))


if __name__ == "__main__":
    main()
