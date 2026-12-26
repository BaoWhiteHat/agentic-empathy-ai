"""Score the matched empathy pilot with unchanged EPITOME classifiers."""
import gc
import hashlib
import os
import sys
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
import numpy as np
import torch
from local_v3_common import BENCH, rows, sha, write_json
from analyze_local_v3_b2 import paired
from run_cloud_empathy_pilot_r2 import OUT, ARMS
sys.path.insert(0, str(BENCH))
from epitome_scorer import BiEncoderAttentionWithRationaleClassification, EpitomeScorer, RobertaTokenizer

data = rows(OUT / 'cases.jsonl')
assert len(data) == len({r['case_id'] for r in data}) == 96
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
tokenizer = RobertaTokenizer.from_pretrained('roberta-base', local_files_only=True)
scores = {r['case_id']: {a: {} for a in ARMS} for r in data}
for dim in ('ER', 'IP', 'EX'):
    weight = BENCH / f'models/reddit_{dim}.pth'
    model = BiEncoderAttentionWithRationaleClassification()
    model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True, mmap=True), strict=True)
    model.eval().to(device)
    scorer = EpitomeScorer.__new__(EpitomeScorer); scorer.tokenizer, scorer.models, scorer.device = tokenizer, {dim: model}, device
    cache = {}
    for row in data:
        for arm in ARMS:
            answer = row['answers'][arm]; key = (row['post'], answer)
            if key not in cache: cache[key] = int(scorer.score(*key)[dim])
            scores[row['case_id']][arm][dim] = cache[key]
    del model, scorer; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print(dim, 'complete', flush=True)
summary, contrasts = {}, {}
for arm in ARMS:
    epi = [sum(scores[r['case_id']][arm].values()) for r in data]
    judge = [sum(r['ratings'][arm]) for r in data]
    summary[arm] = {'epitome': float(np.mean(epi)), 'blind_judge': float(np.mean(judge)),
                    'empty_responses': sum(not r['answers'][arm].strip() for r in data)}
    if arm != 'mini_current':
        contrasts[arm] = {'epitome': paired(epi, [sum(scores[r['case_id']]['mini_current'].values()) for r in data]),
                          'blind_judge': paired(judge, [sum(r['ratings']['mini_current']) for r in data])}
        contrasts[arm]['selection_check'] = (contrasts[arm]['blind_judge']['difference'] >= .20 and
            contrasts[arm]['blind_judge']['ci95'][0] > 0 and contrasts[arm]['epitome']['ci95'][0] >= -.05)
write_json(OUT / 'analysis.json', {'scope': '96 safety-cleared inspected B1 cases', 'source_sha256': sha(OUT / 'cases.jsonl'),
    'means': summary, 'contrasts_vs_mini_current': contrasts, 'epitome_scores': scores,
    'limitations': 'Automated quality judge and EPITOME are proxies. Single-turn cases cannot assess memory or style adaptation.'})
