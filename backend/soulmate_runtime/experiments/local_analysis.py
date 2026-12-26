"""Analyze completed and partial checkpoints without contacting any model API."""
from collections import Counter
from pathlib import Path
from statistics import mean

from .common import OUT, rows, save, sha
from .score import contrast, usage_summary


def memory():
    path = OUT / 'b2/generation.jsonl'; data = rows(path)
    arms = tuple(data[0]['arms'])
    def values(a, metric): return [r['arms'][a][metric] for r in data]
    metrics = ('correct', 'session_recall', 'memory_tokens', 'elapsed_s')
    result = {'scope': '32 previously inspected development cases; Luna generation and ranker',
        'n': len(data), 'means': {a: {**{m: mean(values(a, m)) for m in metrics},
            'ranking': dict(Counter(r['arms'][a]['ranking'] or 'restricted' for r in data)),
            'usage': usage_summary([u for r in data for u in r['arms'][a]['usage']])} for a in arms},
        'paired': {a + ' vs ' + b: {m: contrast(values(a, m), values(b, m)) for m in metrics}
                   for j, a in enumerate(arms) for b in arms[:j]},
        'shared_usage': usage_summary([u for r in data for u in r['shared']]),
        'source_sha256': sha(path),
        'limitations': ['One restricted case included in all arms',
            'GraphMemory control reconstructs the original policy with neutral emotion and a 1200-token cap',
            'Native-budget controls interrupted before generation',
            'Phrase containment can reward answers containing contradictions',
            'Historical 150-case independent result cannot be transferred to Luna']}
    save(OUT / 'b2/analysis.json', result)


def safety():
    root = OUT / 'safety'
    files = {'original240': root/'safety240.jsonl', 'direct240': root/'candidates_v2/direct/safety240/predictions.jsonl',
             'balanced240': root/'balanced_v3/safety240/predictions.jsonl',
             'original_cradle_dev': root/'cradle_dev.jsonl',
             'direct_dev': root/'candidates_v2/direct/development/predictions.jsonl',
             'balanced_partial_dev': root/'balanced_v3/development/predictions.jsonl'}
    from .safety import metrics
    result = {}
    for name, path in files.items():
        if not path.exists(): continue
        data = rows(path)
        if not data: continue
        result[name] = {'n': len(data), 'metrics': metrics(data, 'safety240' if name.endswith('240') else 'cradle_dev'),
                        'source_sha256': sha(path)}
    save(root / 'development_comparison.json', {'results': result, 'limitations': [
        'The balanced CRADLE development checkpoint is incomplete and subject to completion-order bias.',
        'No candidate passed the 240-case revised point gate after the original frozen candidate.',
        'CRADLE official test was used once for the original candidate and is now consumed.',
        'Restriction is an operational proxy for escalation; CRADLE labels differ from the 240-case taxonomy.']})


def context_partial():
    path = OUT / 'context/cases.jsonl'; data = rows(path)
    if not data: return
    from .context import CONDITIONS, ARMS
    result = {'n': len(data), 'complete': len(data) == 60, 'source_sha256': sha(path), 'conditions': {}}
    for c in CONDITIONS:
        subset = [r for r in data if r['condition'] == c]
        if not subset: continue
        result['conditions'][c] = {a: {'n': len(subset), 'accuracy': mean(r['arms'][a]['correct'] for r in subset),
            'coverage': mean(r['arms'][a]['evidence'] for r in subset),
            'memory_tokens': mean(r['arms'][a]['memory_tokens'] for r in subset),
            'usage': usage_summary([u for r in subset for u in r['arms'][a]['usage']])} for a in ARMS}
    result['limitations'] = ['Interrupted by provider quota; selected prefix is unbalanced across facts.',
                             'Synthetic repeated measures. No architecture conclusion is warranted.']
    save(OUT / 'context/partial_analysis.json', result)


if __name__ == '__main__':
    memory(); safety(); context_partial()
