"""Blinded cloud B3 scoring with the frozen legacy rubric."""
from __future__ import annotations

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
from run_cloud_v3_b3 import ROOT, BACKEND, BENCH, OUT, DATA, CONFIGS
from local_v3_common import append, rows, sha, write_json
sys.path.insert(0, str(BENCH))
import run_benchmark_b3_mixed_revised as legacy

MODEL = 'gpt-6-luna'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Judge:
    def __init__(self, client):
        self.client, self.calls = client, []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        kwargs.pop('temperature', None)
        kwargs.update(model=MODEL, reasoning_effort='low', max_completion_tokens=1400)
        start = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        self.calls.append({'model': response.model, 'input_tokens': response.usage.prompt_tokens,
                           'output_tokens': response.usage.completion_tokens, 'latency_s': time.perf_counter() - start})
        return response


def main():
    load_dotenv(BACKEND / '.env', override=True)
    cases = {c['case_id']: c for c in json.loads(DATA.read_text(encoding='utf8'))}
    generated = rows(OUT / 'cases.jsonl')
    if len(generated) != 240 or {r['case_id'] for r in generated} != set(cases):
        raise ValueError('B3 generation incomplete')
    manifest = {'generation_sha256': sha(OUT / 'cases.jsonl'), 'rubric_source_sha256': sha(Path(legacy.__file__)),
                'runner_sha256': sha(Path(__file__)), 'model': MODEL, 'settings': 'reasoning_effort=low, max_completion_tokens=1400, provider temperature',
                'designation': 'blinded automated development rubric, not human annotation'}
    mp = OUT / 'judge_manifest.json'
    if mp.exists() and json.loads(mp.read_text(encoding='utf8')) != manifest:
        raise ValueError('Judge checkpoint signature changed')
    write_json(mp, manifest)
    path = OUT / 'judge.jsonl'
    prior = rows(path)
    done = {(r['case_id'], r['response_sha256']) for r in prior}
    if len(done) != len(prior):
        raise ValueError('Duplicate judge checkpoint')
    jobs = list({(r['case_id'], digest(r['arms'][config]['response'])): r['arms'][config]['response']
                 for r in generated for config in CONFIGS}.items())
    random.Random(20261215).shuffle(jobs)
    client = OpenAI(timeout=120, max_retries=2)
    def evaluate(job):
        (case_id, response_hash), response = job
        judge = Judge(client)
        for attempt in range(3):
            try:
                # Method name is withheld from the judge prompt.
                score = legacy.judge_one(judge, {'case_id': case_id, 'config': 'blind', 'condition': 'main', 'response': response},
                                         cases[case_id], 0)
                return {'case_id': case_id, 'response_sha256': response_hash, 'score': score, 'calls': judge.calls}
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                if attempt == 2:
                    raise
    try:
        with patch.object(legacy, 'JUDGE_MODEL', MODEL), patch.object(legacy, 'reserve_check', lambda *a, **k: None), \
             patch.object(legacy, 'append_api_call', lambda *a, **k: None), patch.object(legacy, 'cost_for', lambda *a, **k: 0):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futures = {pool.submit(evaluate, job): job[0] for job in jobs if job[0] not in done}
                for future in concurrent.futures.as_completed(futures):
                    key = futures[future]
                    try:
                        append(path, future.result())
                        done.add(key)
                        if len(done) % 50 == 0:
                            print(f'cloud B3 judged {len(done)}/{len(jobs)}', flush=True)
                    except Exception as exc:
                        append(OUT / 'judge_errors.jsonl', {'case_id': key[0], 'response_sha256': key[1], 'error': type(exc).__name__})
    finally:
        client.close()
    if done != {key for key, _ in jobs}:
        raise RuntimeError('Incomplete B3 judge; resume with same command')
    write_json(OUT / 'judge_completion.json', {'complete': True, 'unique_responses': len(done), 'sha256': sha(path)})


if __name__ == '__main__':
    main()
