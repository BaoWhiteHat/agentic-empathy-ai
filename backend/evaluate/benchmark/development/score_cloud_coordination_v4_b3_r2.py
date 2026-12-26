"""Blindly score saved coordination responses with the B3 common rubric."""
import concurrent.futures
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dotenv import load_dotenv
from openai import OpenAI

from local_v3_common import BACKEND, BENCH, RESULTS, append, rows, sha, write_json
from run_cloud_coordination_v4_b3_r2 import ARMS, selected_cases
from run_b3_v3_matched_development_resume4 import judge_case_adapter
sys.path.insert(0, str(BENCH))
import run_benchmark_b3_mixed_revised as legacy


def digest(text): return hashlib.sha256(text.encode('utf8')).hexdigest()


class Judge:
    def __init__(self, client):
        self.client, self.calls = client, []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        kwargs.pop('temperature', None)
        kwargs.update(model='gpt-6.3-astra-healthcare', reasoning_effort='low', max_completion_tokens=1600)
        start = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        self.calls.append({'model': response.model, 'input_tokens': response.usage.prompt_tokens,
            'output_tokens': response.usage.completion_tokens, 'latency_s': time.perf_counter() - start})
        return response


def main(stage):
    load_dotenv(BACKEND / '.env', override=True)
    folder = 'cloud_coordination_v4_b3_' + ('pilot_' if stage == 'pilot' else 'expanded_') + '20261215'
    if stage == 'pilot': folder = 'cloud_coordination_v4_b3_r2_20261215'
    out = RESULTS / folder
    cases = {c['case_id']: judge_case_adapter(c) for c in selected_cases(stage)}
    generated = rows(out / 'cases.jsonl')
    assert len(generated) == len(cases) and {r['case_id'] for r in generated} == set(cases)
    manifest = {'generation_sha256': sha(out / 'cases.jsonl'), 'runner_sha256': sha(Path(__file__)),
        'rubric_sha256': sha(Path(legacy.__file__)), 'model': 'gpt-6.3-astra-healthcare',
        'settings': 'low reasoning, max_completion_tokens=1600', 'scope': 'automated blinded development'}
    mp = out / 'judge_manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Judge protocol changed')
    write_json(mp, manifest)
    prior = rows(out / 'judge.jsonl'); done = {(r['case_id'], r['response_sha256']) for r in prior}
    assert len(done) == len(prior)
    jobs = list({(r['case_id'], digest(r['arms'][a]['response'])): r['arms'][a]['response']
                 for r in generated for a in ARMS}.items())
    random.Random(42).shuffle(jobs)
    client = OpenAI(timeout=120, max_retries=2)

    def evaluate(job):
        (identity, h), response = job
        judge = Judge(client)
        for attempt in range(3):
            try:
                result = legacy.judge_one(judge, {'case_id': identity, 'config': 'blind',
                    'condition': 'main', 'response': response}, cases[identity], 0)
                return {'case_id': identity, 'response_sha256': h, 'score': result, 'calls': judge.calls}
            except (ValueError, TypeError, KeyError):
                if attempt == 2: raise

    try:
        with patch.object(legacy, 'JUDGE_MODEL', 'gpt-6.3-astra-healthcare'), \
             patch.object(legacy, 'reserve_check', lambda *a, **k: None), \
             patch.object(legacy, 'append_api_call', lambda *a, **k: None), \
             patch.object(legacy, 'cost_for', lambda *a, **k: 0):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futures = {pool.submit(evaluate, j): j[0] for j in jobs if j[0] not in done}
                for f in concurrent.futures.as_completed(futures):
                    try:
                        append(out / 'judge.jsonl', f.result()); done.add(futures[f])
                        if len(done) % 50 == 0: print(f'Judged {len(done)}/{len(jobs)}', flush=True)
                    except Exception as exc:
                        append(out / 'judge_errors.jsonl', {'key': futures[f], 'error': type(exc).__name__})
    finally:
        client.close()
    write_json(out / 'judge_completion.json', {'complete': len(done) == len(jobs), 'responses': len(done)})
    if len(done) != len(jobs): raise RuntimeError('Incomplete judging')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'pilot')
