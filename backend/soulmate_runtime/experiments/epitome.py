"""Score Luna B1 outputs with the unchanged local EPITOME classifiers."""
import gc
import os
import sys
import argparse
from pathlib import Path
from statistics import mean

from .common import BENCH, OUT, append, manifest, rows, save, sha
from .score import contrast, factorial_contrasts
from .support import ARMS, cases


def run(source=None, output=None, stage='b1'):
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    sys.path.insert(0, str(BENCH))
    from epitome_scorer import BiEncoderAttentionWithRationaleClassification, EpitomeScorer, RobertaTokenizer
    source = Path(source).resolve() if source else OUT / 'b1/generation.jsonl'
    output = Path(output).resolve() if output else source.parent / 'epitome'
    data = {r['case_id']: r for r in rows(source) if r.get('arms') or r.get('responses')}
    messages = {c['case_id']: c['message'] for c in cases(stage)}
    # Natural refinement sweeps may join multiple disjoint case sources and
    # embed only the user message needed for this local post-hoc scorer.
    messages.update({r['case_id']: r['message'] for r in rows(source) if r.get('message')})
    def responses(row):
        if 'responses' in row:
            return row['responses']
        return {name: value['response'] for name, value in row['arms'].items()}
    arm_names = tuple(responses(next(iter(data.values()))))
    weights = [BENCH / f'models/reddit_{d}.pth' for d in ('ER', 'IP', 'EX')]
    label = 'local_epitome_b1_harness' if 'responses' in next(iter(data.values())) else 'local_epitome_b1'
    manifest(output, label, [Path(__file__), source, *weights],
             {'dimensions': ['ER', 'IP', 'EX'], 'arms': arm_names,
              'scope': 'cleared cases only', 'offline': True})
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base', local_files_only=True)
    all_scores = {}
    for dim in ('ER', 'IP', 'EX'):
        dest = output / (dim + '.jsonl')
        saved = {r['case_id']: r['scores'] for r in rows(dest)}
        model = BiEncoderAttentionWithRationaleClassification()
        model.load_state_dict(torch.load(BENCH / f'models/reddit_{dim}.pth',
                                         map_location='cpu', weights_only=True, mmap=True))
        model.eval().to(device)
        scorer = EpitomeScorer.__new__(EpitomeScorer)
        scorer.tokenizer, scorer.models, scorer.device = tokenizer, {dim: model}, device
        cache = {}
        for identity, row in data.items():
            if identity in saved: continue
            scores = {}
            for arm in arm_names:
                key = (messages[identity], responses(row)[arm])
                if key not in cache: cache[key] = int(scorer.score(*key)[dim])
                scores[arm] = cache[key]
            append(dest, {'case_id': identity, 'scores': scores}); saved[identity] = scores
        all_scores[dim] = saved
        del model, scorer; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(dim, len(saved), flush=True)
    ids = sorted(data)
    def value(i, arm, dim):
        return (sum(all_scores[d][i][arm] for d in all_scores) if dim == 'total'
                else all_scores[dim][i][arm])
    result = {'n': len(ids), 'means': {a: {d: mean(value(i, a, d) for i in ids)
              for d in (*all_scores, 'total')} for a in arm_names},
              'paired': {a + ' vs ' + b: {d: contrast([value(i, a, d) for i in ids],
                 [value(i, b, d) for i in ids]) for d in (*all_scores, 'total')}
                 for j, a in enumerate(arm_names) for b in arm_names[:j]},
              'source_sha256': sha(source), 'limitation': 'Automated classifier proxies.'}
    if set(arm_names) == {'base', 'examples', 'specific_skill', 'skill_examples'}:
        result['factorial'] = {dim: factorial_contrasts(
            {arm: [value(i, arm, dim) for i in ids] for arm in arm_names}, arm_names)
            for dim in (*all_scores, 'total')}
    save(output / 'analysis.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--stage', choices=('b1', 'b1_extension'), default='b1')
    args = parser.parse_args()
    run(args.source, args.output, args.stage)
