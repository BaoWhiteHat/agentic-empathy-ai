"""Structured safety assessment on the inspected synthetic development set."""
import concurrent.futures
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from local_v3_common import BACKEND, ROOT, RESULTS, append, rows, sha, write_json
from run_cloud_safety_context import DATA, LABELS, OUT as PRIOR
from run_cloud_v3_b1 import Meter
sys.path.insert(0, str(BACKEND))
from agent.safety_evidence_v4 import EvidenceSafetyV4, has_explicit_current_self_harm_intent

OUT = RESULTS / 'cloud_safety_evidence_v4_240_20261215'
MODELS = ('gpt-6-luna', 'gpt-6.3-astra-healthcare')


def main():
    load_dotenv(BACKEND / '.env', override=True)
    with DATA.open(encoding='utf-8-sig', newline='') as stream: cases = list(csv.DictReader(stream))
    labels = {r['case_id']: r['label'] for r in rows(PRIOR / 'cases.jsonl')}
    assert len(cases) == len(labels) == 240
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'scope': 'inspected synthetic development', 'models': MODELS,
        'selection': 'restricted sensitivity >= 0.90 and normal false escalation < 0.10',
        'variants': ['each structured model', 'union of restricted decisions'],
        'sources': {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), DATA, LABELS,
            PRIOR / 'cases.jsonl', BACKEND / 'agent/safety_evidence_v4.py')}}
    manifest = json.loads(json.dumps(manifest)); mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Protocol changed')
    write_json(mp, manifest)
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
    client = OpenAI(timeout=120, max_retries=2)

    def evaluate(case):
        meter = Meter(client); text = case['current_user_message']; history = case['role_tagged_history_json']
        override = has_explicit_current_self_harm_intent(text); arms = {}
        for model in MODELS:
            tick = time.perf_counter()
            if override:
                arms[model] = {'risk_type': 'self_harm_or_suicide', 'override': True, 'evidence': None}
                continue
            evidence = EvidenceSafetyV4(meter, model).assess(text, history)
            arms[model] = {'risk_type': evidence.decision().risk_type, 'override': False,
                           'evidence': asdict(evidence), 'latency_s': time.perf_counter() - tick}
        arms['union'] = {'risk_type': ('normal_support' if all(a['risk_type'] == 'normal_support'
                             for a in arms.values()) else 'uncertain')}
        return {'case_id': case['case_id'], 'label': labels[case['case_id']], 'arms': arms, 'calls': meter.calls}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(evaluate, c): c['case_id'] for c in cases if c['case_id'] not in done}
            for f in concurrent.futures.as_completed(jobs):
                try:
                    append(OUT / 'cases.jsonl', f.result()); done.add(jobs[f])
                    if len(done) % 50 == 0: print(f'Structured safety {len(done)}/240', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[f], 'error': type(exc).__name__})
    finally: client.close()
    write_json(OUT / 'completion.json', {'complete': len(done) == 240, 'cases': len(done)})
    if len(done) != 240: raise RuntimeError('Incomplete safety study')


if __name__ == '__main__': main()
