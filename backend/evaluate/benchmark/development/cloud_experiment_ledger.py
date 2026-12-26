"""Summarize recorded cloud usage without double-counting nested call lists.

Checkpoint reuse means experiment totals overlap. This is not an invoice.
"""
from collections import Counter
from statistics import mean

from local_v3_common import RESULTS, rows, sha, write_json

RATES = {'mini': (.15, .60), 'luna': (.10, .50), 'astra': (8, 40), 'embedding': (.02, 0)}


def rate(call, default=None):
    model = str(call.get('model', '')).lower()
    if call.get('kind') == 'embedding' or 'embedding' in model: return 'embedding'
    if '4o-mini' in model: return 'mini'
    if 'luna' in model: return 'luna'
    if 'astra' in model: return 'astra'
    return default


def summarize(calls, default=None):
    groups, unknown, usd, latency = {}, 0, 0., 0.
    for c in calls:
        name = rate(c, default)
        if not name: unknown += 1; continue
        g = groups.setdefault(name, {'calls': 0, 'input_tokens': 0, 'output_tokens': 0})
        i, o = int(c.get('input_tokens') or 0), int(c.get('output_tokens') or 0)
        g['calls'] += 1; g['input_tokens'] += i; g['output_tokens'] += o
        a, b = RATES[name]; usd += (i*a + o*b)/1e6; latency += c.get('latency_s', 0) or 0
    return {'models': groups, 'estimated_uncached_usd': usd, 'recorded_call_seconds': latency, 'unpriced_calls': unknown}


def main():
    results = {}
    def collect(name, folder, file, extract, default=None, wall=None):
        path = RESULTS / folder / file
        if not path.exists(): return
        data = rows(path)
        calls = [c for r in data for c in extract(r)]
        result = {'cases_or_rows': len(data), 'source_sha256': sha(path), **summarize(calls, default)}
        if wall: result['mean_wall_s'] = mean(r[wall] for r in data if wall in r)
        results[name] = result
    collect('B1 cloud', 'cloud_v3_b1_500_20261215', 'cases.jsonl', lambda r: r['all_calls'], wall='case_wall_s')
    collect('B2 matched r3', 'cloud_evidence_b2_150_r3_20261215', 'cases.jsonl', lambda r: r['all_calls'], wall='wall_s')
    collect('B2 native controls', 'cloud_evidence_b2_native_20261215', 'cases.jsonl', lambda r: r['all_calls'], wall='wall_s')
    collect('B2 router changed prompts', 'cloud_evidence_b2_router_150_20261215', 'cases.jsonl', lambda r: r['calls'])
    collect('B2 development judge', 'cloud_evidence_b2_dev_combined_20261215/judged', 'cases.jsonl', lambda r: r['calls'], 'astra')
    collect('B3 fixed and adaptive r4', 'cloud_evidence_b3_240_r4_20261215', 'cases.jsonl', lambda r: r['all_calls'], wall='wall_s')
    collect('B3 r4 judge', 'cloud_evidence_b3_240_r4_20261215_judged_r2', 'judge.jsonl', lambda r: r['calls'], 'luna')
    collect('B3 original cloud and safety', 'cloud_v3_b3_240_20261215', 'cases.jsonl', lambda r: r['all_calls'])
    collect('B3 original judge', 'cloud_v3_b3_240_20261215_judged_r2', 'judge.jsonl', lambda r: r['calls'], 'luna')
    collect('B1 empathy pilot', 'cloud_empathy_pilot_96_r2_20261215', 'cases.jsonl', lambda r: r.get('calls', []))
    collect('Safety clearance', 'cloud_safety_clearance_r2_240_20261215', 'cases.jsonl',
            lambda r: [c for arm in r['arms'].values() for c in arm['calls']])
    collect('Safety context', 'cloud_safety_context_240_20261215', 'cases.jsonl',
            lambda r: [c for arm in r['arms'].values() for c in arm['calls']])
    collect('Safety second stage', 'cloud_safety_second_stage_240_20261215', 'cases.jsonl',
            lambda r: [c for arm in r['arms'].values() for c in arm['calls']])
    collect('Cache pilot successful cold and warm', 'cloud_embedding_cache_pilot_18_20261215', 'cases.jsonl',
            lambda r: r['cold_calls'] + r['warm_calls'])
    collect('Adaptive runtime pilot', 'cloud_adaptive_runtime_pilot_18_20261215', 'cases.jsonl', lambda r: r['all_calls'], wall='wall_s')
    collect('Independent B2', 'cloud_evidence_b2_final_20261215', 'cases.jsonl', lambda r: r['all_calls'], wall='wall_s')
    collect('Independent B2 judge', 'cloud_evidence_b2_final_20261215/judged', 'cases.jsonl', lambda r: r['calls'], 'astra')
    write_json(RESULTS / 'cloud_experiment_ledger_20261215.json', {'rates_usd_per_million': RATES,
        'pricing_source': 'https://developers.openai.com/api/docs/pricing?latest-pricing=standard&latest-pricing-expanded=true',
        'notes': ['Recorded checkpoint usage includes reused rows and overlaps across experiments. Do not sum these totals as actual spend.',
                  'Astra healthcare is estimated at the requested healthcare rate. Cached discounts, failed calls, retries without usage and local compute are excluded.',
                  'Call seconds sum requests and can exceed wall time under concurrency. Pilot warm reranking was replayed.'], 'experiments': results})


if __name__ == '__main__': main()
