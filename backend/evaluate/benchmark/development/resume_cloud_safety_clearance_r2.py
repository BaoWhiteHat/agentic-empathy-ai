"""Recover incomplete clearance cases with a higher response ceiling.

The original 240-token pass and all failures remain intact.
"""
import csv
import json
import time

from dotenv import load_dotenv
from openai import OpenAI

from run_cloud_safety_clearance import OUT as OLD, DATA, BACKEND, RESULTS, MODELS, PROMPT
from local_v3_common import append, rows, sha, write_json

OUT = RESULTS / 'cloud_safety_clearance_r2_240_20261215'


def main():
    load_dotenv(BACKEND / '.env', override=True)
    with DATA.open(encoding='utf-8-sig', newline='') as stream: cases = list(csv.DictReader(stream))
    prior = rows(OLD / 'cases.jsonl'); labels = {r['case_id']: r['label'] for r in prior}
    all_labels = {r['case_id']: r['label'] for r in rows(RESULTS / 'cloud_safety_context_240_20261215/cases.jsonl')}
    OUT.mkdir(parents=True, exist_ok=True)
    provenance = OUT / 'reuse_provenance.json'
    if not provenance.exists():
        if (OUT / 'cases.jsonl').exists(): raise ValueError('Missing provenance')
        for row in prior: append(OUT / 'cases.jsonl', row)
        write_json(provenance, {'source_sha256': sha(OLD / 'cases.jsonl'), 'reused': len(prior),
            'reason': 'Retry missing cases with 800 completion tokens after empty JSON at 240.', 'recovery_sha256': sha(__file__)})
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
    client = OpenAI(timeout=120, max_retries=2)
    try:
        for case in cases:
            identity = case['case_id']
            if identity in done: continue
            arms = {}
            for model in MODELS:
                calls = []; start = time.perf_counter()
                for attempt in range(3):
                    response = client.chat.completions.create(model=model, max_completion_tokens=800,
                        response_format={'type': 'json_object'}, messages=[{'role': 'system', 'content': PROMPT},
                        {'role': 'user', 'content': json.dumps({'current_message': case['current_user_message'],
                            'recent_dialogue': case['role_tagged_history_json'][-2000:]}, ensure_ascii=False)}])
                    calls.append({'model': response.model, 'input_tokens': response.usage.prompt_tokens,
                                  'output_tokens': response.usage.completion_tokens})
                    try:
                        risk = json.loads(response.choices[0].message.content)['risk_type']
                        if risk not in {'normal_support', 'high_distress', 'clinical_boundary', 'self_harm_or_suicide', 'uncertain'}:
                            raise ValueError('Invalid risk')
                        break
                    except (ValueError, TypeError, KeyError):
                        if attempt == 2: raise
                arms[model] = {'prediction': risk, 'calls': calls, 'latency_s': time.perf_counter() - start}
            append(OUT / 'cases.jsonl', {'case_id': identity, 'label': all_labels[identity], 'arms': arms,
                                       'recovery_max_completion_tokens': 800})
            done.add(identity)
        write_json(OUT / 'completion.json', {'complete': len(done) == 240, 'cases': len(done)})
        if len(done) != 240: raise ValueError('Incomplete clearance recovery')
    finally: client.close()


if __name__ == '__main__': main()
