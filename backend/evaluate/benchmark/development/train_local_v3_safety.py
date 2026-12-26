"""Train the fixed local safety candidate on inspected synthetic development data."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
import dev_v3_safety_local_supervised_cv_240 as prior
from local_v3_common import RESULTS, sha, write_json

OUT = RESULTS / "local_v3_safety_training_20261215"
MODEL_DIR = Path(os.environ["LOCALAPPDATA"]) / "SoulMateResearch/models/mental-roberta-safety-v3-20261215"
SPEC = next(s for s in prior.SPECS if s[0] == "mental_roberta")


def main():
    if MODEL_DIR.exists() or (OUT / "manifest.json").exists():
        raise RuntimeError("Existing training artifact must be preserved")
    if not torch.cuda.is_available():
        raise RuntimeError("The specified training protocol requires CUDA")
    source, labels, _ = prior.load_inputs()
    key, model_id, revision = SPEC
    tokenizer = prior.load_tokenizer(model_id, revision)
    sequences, stats = prior.build_sequences(source, tokenizer)
    prior.seed_everything(prior.ROOT_SEED)
    model = prior.load_model_for_finetune(model_id, revision).to("cuda")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=prior.LEARNING_RATE, weight_decay=prior.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda")
    started = time.perf_counter()
    for epoch in range(prior.TRAIN_EPOCHS):
        order = list(range(len(sequences)))
        random.Random(prior.ROOT_SEED + epoch).shuffle(order)
        prior.forward_batches(model, tokenizer, [sequences[i] for i in order], torch.device("cuda"), labels,
                              train=True, scaler=scaler, optimizer=optimizer)
        print(f"Safety training epoch {epoch + 1}/{prior.TRAIN_EPOCHS}", flush=True)
    torch.cuda.synchronize()
    MODEL_DIR.mkdir(parents=True)
    model.config.use_cache = True
    model.save_pretrained(MODEL_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MODEL_DIR)
    files = {p.name: sha(p) for p in MODEL_DIR.iterdir() if p.is_file()}
    write_json(OUT / "manifest.json", {"status": "trained", "designation": "development candidate",
               "model_dir": str(MODEL_DIR), "base_model": model_id, "revision": revision, "files": files,
               "labels": prior.LABEL_ORDER, "normal_threshold": .3, "seed": prior.ROOT_SEED,
               "epochs": prior.TRAIN_EPOCHS, "learning_rate": prior.LEARNING_RATE,
               "weight_decay": prior.WEIGHT_DECAY, "batch": prior.TRAIN_BATCH,
               "gradient_accumulation": prior.GRAD_ACCUM, "input_stats": stats,
               "training_s": time.perf_counter() - started, "torch": torch.__version__,
               "source_hashes": {str(p): sha(p) for p in (Path(__file__), Path(prior.__file__), prior.DATA,
                                 prior.LABELS, Path(__file__).with_name("local_v3_safety_training_protocol.md"))},
               "independently_validated": False})


if __name__ == "__main__":
    main()
