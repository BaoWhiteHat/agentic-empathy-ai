"""Generation coverage, safety/RAG strata and disjoint runtime/indexing accounting."""
import json
from pathlib import Path
from .core import summary


def summarize(run_path):
    root=Path(run_path);manifest=json.loads((root/'manifest.json').read_text())
    rows=[json.loads(p.read_text()) for p in (root/'responses').glob('*.json')]
    failures=[json.loads(p.read_text()) for p in (root/'failures').glob('*.json')] if (root/'failures').exists() else []
    results={}
    for config in manifest['configurations']:
        selected=[r for r in rows if r['configuration']==config['id']]
        known_usage=sum(bool(r.get('usage')) for r in selected)
        traces=[r['trace'] for r in selected]
        cleared=sum(t.get('safety_restricted') is False for t in traces)
        injected=sum(t.get('examples_injected') is True for t in traces)
        results[config['id']]={'expected':len(manifest['case_ids']),'completed':len(selected),
            'missing':len(manifest['case_ids'])-len(selected),
            'usage_known_cases':known_usage,'usage_missing_cases':len(selected)-known_usage,
            'failed_attempts':sum(r['configuration']==config['id'] for r in failures),
            'safety_restricted':sum(t.get('safety_restricted') is True for t in traces),
            'cleared':cleared,'safety_trace_unknown':sum('safety_restricted' not in t for t in traces),
            'retrieval_active':sum(t.get('retrieval_active') is True for t in traces),
            'examples_injected':injected,'injection_rate_among_completed_cleared':injected/cleared if cleared else None,
            'runtime_seconds':summary([r['usage']['end_to_end_seconds'] if r.get('usage') else None for r in selected],len(selected)),
            'runtime_usage':{k:sum(r['usage'].get(k,0) for r in selected if r.get('usage')) if known_usage else None for k in
                ('input_tokens','cached_input_tokens','output_tokens','reasoning_tokens','embedding_tokens','api_requests')},
            'indexing_usage':{k:sum(r.get('offline_indexing',{}).get(k,0) for r in selected) if any('offline_indexing' in r for r in selected) else None for k in
                ('embedding_tokens','api_requests','end_to_end_seconds')},
            'cost_coverage':'No numeric cost claimed without explicit price/billing evidence'}
        for field in ('estimated_cost','recorded_cost'):
            values=[r['usage'].get(field) if r.get('usage') else None for r in selected]
            results[config['id']][field]=sum(values) if values and all(v is not None for v in values) else None
    return {'generation':results,'split':manifest['split'],'generation_identity':manifest['identity'],
            'failure_usage':'Partial successful calls are retained in failure journals; failed-provider usage may be unknown',
            'source_scope':'Smoke test' if 'limit' in manifest['identity'].get('selection','') else 'See generation identity'}
