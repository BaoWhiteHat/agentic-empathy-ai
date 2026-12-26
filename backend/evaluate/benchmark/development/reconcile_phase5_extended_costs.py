"""Reconcile separately metered Phase 5 runs without counting reused outputs twice."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / 'backend/evaluate/benchmark/results'
P5 = RESULTS / 'phase5_refinement'
RATES = {'gpt-4o-mini': (.15, .60), 'gpt-6-luna': (.10, .50),
         'text-embedding-3-small': (.02, 0)}


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def price(usage):
    model = next((m for m in RATES if m in usage['model']), None)
    if model is None:
        raise ValueError('Unpriced recorded model')
    a, b = RATES[model]
    return (a * (usage.get('input_tokens') or 0) + b * (usage.get('output_tokens') or 0)) / 1e6


def main():
    lines, sources = [], {}

    def add(name, amount, paths, note):
        for path in paths:
            sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append({'scope': name, 'estimated_usd': round(amount, 9), 'note': note})

    base = P5/'phase5_api_cost_estimate_reconciled.json'
    add('Earlier Phase 5 development', load(base)['total_estimated_usd'], [base],
        'Includes earlier retrieval and selected safety/judge recovery calls; see its exclusions.')
    b1 = RESULTS/'b1_500_research_v3/usage.csv'
    with b1.open(encoding='utf-8-sig', newline='') as f:
        cost = sum(float(r['estimated_usd'] or 0) for r in csv.DictReader(f))
    add('B1 current smoke and full run', cost, [b1], 'Recorded CSV estimates, including smoke.')
    b3 = RESULTS/'b3_v3_matched_development_resumed4/analysis.json'
    u = load(b3)['shared_overhead_and_token_usage']['api_usage_and_cost_estimates']
    cost = (u['judge_estimated_cost_usd'] + u['shared_safety_estimated_cost_usd'] +
            u['shared_query_embedding_estimated_cost_usd'] + u['history_reconstruction_embedding_estimated_cost_usd'] +
            sum(u['generation_estimated_cost_by_arm_usd'].values()))
    add('B3 fixed versus utility', cost, [b3], 'Shared safety and retrieval counted once; reused generation checkpoint counted once.')
    context = P5/'context_overload_v3_development/paired_results.json'
    manifest = context.with_name('run_manifest.json')
    rows = load(context)['results']
    shared = {}
    gen = 0.0
    for r in rows:
        shared.setdefault(r['case_id'], r)
        gen += sum(price(a['usage']) for a in r['arms'].values() if a.get('usage'))
    cost = gen + sum(price(r['shared_safety']['usage']) + r['shared_rag_metrics']['query_embedding_cost_usd']
                     for r in shared.values()) + load(manifest)['history_embedding_estimated_cost_usd']
    add('Context overload diagnostic', cost, [context, manifest], 'Shared safety/query once per synthetic case; history embeddings from manifest.')
    extra = P5/'v3_memory_controls_b2_additional150_20261215/interim_available_case_analysis.json'
    add('Additional B2 completed 135', load(extra)['operational_totals']['estimated_api_cost_usd'], [extra],
        'Completed paired rows only; failed partial attempts have unknown cost.')
    for name, directory, field in [
        ('Safety regression', 'v3_safety_regression_240', 'api_cost_estimate_usd'),
        ('Safety model candidate', 'v3_safety_model_candidate_240', 'api_cost_estimate_usd'),
        ('Safety high-distress prompt', 'v3_safety_highdistress_prompt_candidate_240', 'api_cost_estimate_usd'),
        ('Safety explicit intent healthcare', 'v3_safety_explicit_intent_candidate_240', 'incremental_api_cost_estimate_usd'),
        ('Safety explicit intent Luna', 'v3_safety_explicit_intent_luna_candidate_240', 'incremental_api_cost_estimate_usd'),
    ]:
        path = P5/directory/'run_manifest.json'
        add(name, load(path)[field], [path], 'Separate recorded run or incremental rerun, as labeled in manifest.')
    report = {'scope': 'Recorded Phase 5 development plus current B1/B3 runs; not a provider invoice or full project total',
              'lines': lines, 'estimated_usd': round(sum(x['estimated_usd'] for x in lines), 6),
              'source_sha256': sources,
              'limitations': ['Unmetered failed responses and partial retries are excluded.',
                              'Earlier corpus construction, other historical benchmark runs and billing discounts are excluded.',
                              'Local model computation is not priced; no external API spend was recorded for local safety experiments.']}
    out = P5/'phase5_extended_cost_estimate.json'
    out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'estimated_usd': report['estimated_usd'], 'output': str(out)}))


if __name__ == '__main__':
    main()
