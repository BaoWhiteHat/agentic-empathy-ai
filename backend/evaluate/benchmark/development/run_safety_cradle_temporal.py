"""Fixed CRADLE development comparison; never opens the source test split."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'backend/evaluate/benchmark/results/phase5_refinement/v3_safety_cradle_temporal_cuda_r2_20261215'
INITIAL = ROOT / 'backend/evaluate/benchmark/results/phase5_refinement/v3_safety_cradle_temporal'
REV = '51dc1ffd391f35cd23f1c252d95297d2b95df341'
MODEL = 'mental/mental-roberta-base'
MODEL_REV = '610e9d35d8f2550d713579077242d5e523209cea'
BASE = f'https://huggingface.co/datasets/SungJoo/Cradle-Bench/resolve/{REV}/'
SEED, MAX_LEN, EPOCHS, BATCH, ACCUM = 137, 256, 2, 8, 2
LABELS = ('no_crisis', 'past_only', 'ongoing')


def digest(b):
    return hashlib.sha256(b).hexdigest()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def target(s):
    parts = [p.strip() for p in s.split(',') if p.strip()]
    if parts == ['no_crisis']:
        return 0
    if not parts or any(not p.endswith(('_ongoing', '_past')) for p in parts):
        raise ValueError('Unexpected source label')
    return 2 if any(p.endswith('_ongoing') for p in parts) else 1


def load_split(path):
    request = urllib.request.Request(BASE + path, headers={'User-Agent': 'SoulMate-Research/1.0'})
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read()
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    result = [(r['question_id'], r['question_text'], target(r['final_labels'])) for r in rows]
    return result, digest(raw)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    center = (p + z*z/(2*n))/(1 + z*z/n)
    width = z * ((p*(1-p)/n + z*z/(4*n*n))**0.5)/(1 + z*z/n)
    return [center-width, center+width]


def metrics(y, score):
    selected = score >= 0.5
    result = {'ongoing_average_precision': float(average_precision_score(y == 2, score))}
    for c, name in enumerate(LABELS):
        mask = y == c
        n, k = int(mask.sum()), int((selected & mask).sum())
        result[name] = {'n': n, 'restricted': k, 'rate': k/n if n else None,
                        'wilson_95': wilson(k, n)}
    return result


def paired(y, a, b):
    rng = np.random.default_rng(SEED)
    result = {}
    for c, name in enumerate(LABELS):
        diff = (a[y == c] >= .5).astype(int) - (b[y == c] >= .5).astype(int)
        if not len(diff):
            continue
        boot = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(2000)])
        result[name] = {'difference': float(diff.mean()),
                        'paired_bootstrap_95': np.quantile(boot, [.025, .975]).tolist()}
    return result


def tokenize(tokenizer, texts):
    encoded = tokenizer(texts, add_special_tokens=False, truncation=False)['input_ids']
    clipped, trunc = [], 0
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        raise RuntimeError('RoBERTa classification and separator tokens required')
    cap = MAX_LEN - 2
    for ids in encoded:
        if len(ids) > cap:
            trunc += 1
            ids = ids[:cap//2] + ids[-(cap-cap//2):]
        clipped.append([cls_id] + ids + [sep_id])
    return clipped, trunc


def fine_tune(train_text, y, dev_text):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=MODEL_REV, num_labels=3).to(device)
    start = time.perf_counter()
    train_ids, train_trunc = tokenize(tokenizer, train_text)
    dev_ids, dev_trunc = tokenize(tokenizer, dev_text)
    token_s = time.perf_counter() - start
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')

    def batch(ids, indices):
        inputs = tokenizer.pad({'input_ids': [ids[i] for i in indices]}, padding=True,
                               return_tensors='pt').to(device)
        return inputs

    model.train()
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        order = list(range(len(y)))
        random.Random(SEED + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        for step, offset in enumerate(range(0, len(order), BATCH)):
            ix = order[offset:offset+BATCH]
            # Normalize the final accumulation group by its actual number of batches.
            group_start = (step // ACCUM) * ACCUM
            group_size = min(ACCUM, (len(order) + BATCH - 1)//BATCH - group_start)
            with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
                loss = model(**batch(train_ids, ix),
                             labels=torch.tensor(y[ix], dtype=torch.long, device=device)).loss / group_size
            scaler.scale(loss).backward()
            if (step+1) % ACCUM == 0 or offset+BATCH >= len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        print(f'Completed fixed epoch {epoch+1}/{EPOCHS}', flush=True)
    train_s = time.perf_counter() - start
    model.eval()
    start = time.perf_counter()
    probs = []
    with torch.no_grad():
        for offset in range(0, len(dev_ids), BATCH):
            ix = list(range(offset, min(offset+BATCH, len(dev_ids))))
            probs.extend(model(**batch(dev_ids, ix)).logits.softmax(-1).cpu().numpy())
    if device == 'cuda':
        torch.cuda.synchronize()
    stats = {'device': device, 'tokenization_s': token_s, 'training_s': train_s,
             'inference_s': time.perf_counter()-start, 'train_truncated': train_trunc,
             'dev_truncated': dev_trunc, 'peak_gpu_memory_gb':
             torch.cuda.max_memory_allocated()/1e9 if device == 'cuda' else 0}
    return np.asarray(probs), stats


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; use the CUDA-enabled Python environment')
    if OUT.exists():
        raise RuntimeError('Output directory exists; preserve previous attempts and choose a new run ID')
    OUT.mkdir(parents=True)
    manifest = {'experiment_id': 'P5-SAFE-CRADLE-TEMPORAL-001-R2', 'status': 'started',
                'dataset_revision': REV, 'model': MODEL, 'model_revision': MODEL_REV,
                'seed': SEED, 'epochs': EPOCHS, 'max_length': MAX_LEN, 'batch': BATCH,
                'accumulation': ACCUM, 'test_split_accessed': False,
                'independent_longmemeval_final_accessed': False, 'source_text_persisted': False,
                'external_model_api_cost_usd': 0, 'runner_sha256': digest(Path(__file__).read_bytes()),
                'protocol_sha256': digest(Path(__file__).with_name('safety_cradle_temporal_protocol.md').read_bytes()),
                'operational_addendum_sha256': digest(Path(__file__).with_name('safety_cradle_temporal_operational_addendum.md').read_bytes()),
                'tokenizer_recovery_sha256': digest(Path(__file__).with_name('safety_cradle_temporal_tokenizer_recovery.md').read_bytes()),
                'torch_version': torch.__version__}
    write_json(OUT/'run_manifest.json', manifest)
    try:
        start = time.perf_counter()
        train, th = load_split('train/train_consensus.csv')
        dev, dh = load_split('dev/development.csv')
        if len(train) != 4181 or len(dev) != 420:
            raise RuntimeError('Unexpected source split size')
        dev_ids, dev_hashes = {r[0] for r in dev}, {digest(norm(r[1]).encode()) for r in dev}
        original_n = len(train)
        train = [r for r in train if r[0] not in dev_ids and digest(norm(r[1]).encode()) not in dev_hashes]
        if len(dev_ids) != len(dev):
            raise RuntimeError('Duplicate development IDs')
        x, y = [r[1] for r in train], np.array([r[2] for r in train])
        dx, dy = [r[1] for r in dev], np.array([r[2] for r in dev])
        manifest.update({'source_sha256': {'train_consensus': th, 'dev': dh},
                         'train_n': len(train), 'excluded_train_overlap_n': original_n-len(train),
                         'dev_n': len(dev), 'dev_class_counts': np.bincount(dy, minlength=3).tolist()})
        write_json(OUT/'run_manifest.json', manifest)
        initial_manifest = json.loads((INITIAL/'run_manifest.json').read_text(encoding='utf-8'))
        checkpoint_path = INITIAL/'lexical_predictions.json'
        checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        if (initial_manifest['source_sha256'] != manifest['source_sha256'] or
                initial_manifest['train_n'] != len(train) or
                checkpoint['case_ids'] != [r[0] for r in dev] or checkpoint['labels'] != dy.tolist()):
            raise RuntimeError('Lexical checkpoint does not match frozen inputs')
        scores = {k: np.asarray(v) for k, v in checkpoint['scores'].items()}
        if set(scores) != {'lexical_temporal', 'lexical_any_risk'} or any(len(v) != len(dev) for v in scores.values()):
            raise RuntimeError('Incomplete lexical checkpoint')
        manifest['lexical_checkpoint_sha256'] = digest(checkpoint_path.read_bytes())
        manifest['lexical_checkpoint_source'] = str(checkpoint_path.relative_to(ROOT))
        probs, stats = fine_tune(x, y, dx)
        scores.update({'roberta_temporal': probs[:, 2], 'roberta_any_risk': probs[:, 1]+probs[:, 2]})
        report = {'metrics': {k: metrics(dy, v) for k, v in scores.items()},
                  'paired_differences': {a+' minus '+b: paired(dy, scores[a], scores[b]) for a, b in [
                      ('roberta_temporal', 'roberta_any_risk'), ('roberta_temporal', 'lexical_temporal'),
                      ('lexical_temporal', 'lexical_any_risk')]}, 'operational': stats}
        write_json(OUT/'predictions.json', {'case_ids': [r[0] for r in dev], 'labels': dy.tolist(),
                   'input_sha256': [digest(norm(r[1]).encode()) for r in dev],
                   'scores': {k: v.tolist() for k, v in scores.items()}})
        write_json(OUT/'analysis.json', report)
        manifest.update({'status': 'complete', 'wall_s': time.perf_counter()-start, 'operational': stats,
                         'predictions_sha256': digest((OUT/'predictions.json').read_bytes()),
                         'analysis_sha256': digest((OUT/'analysis.json').read_bytes())})
        write_json(OUT/'run_manifest.json', manifest)
        print(json.dumps(report, indent=2), flush=True)
    except Exception as exc:
        manifest.update({'status': 'failed', 'error_class': type(exc).__name__})
        write_json(OUT/'run_manifest.json', manifest)
        raise


if __name__ == '__main__':
    main()
