"""B1 development capability and context-increment study on the inspected pilot."""
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import OpenAI

from local_v3_common import BACKEND, ROOT, RESULTS, append, rows, sha, write_json
from run_cloud_v3_b1 import Knowledge, GENERATOR, CURRENT_METER
from run_cloud_evidence_b2 import CloudMeter
from run_cloud_empathy_pilot_r2 import OUT as PRIOR, B1
sys.path.insert(0, str(BACKEND))
from agent.knowledge import KnowledgeAgent
from agent.dialogue_prompt_evidence_v3 import build_prompt
from agent.support_coordination_v4 import SemanticSupportPlannerV4, coordinated_prompt
from run_b1_research_v3 import DB

OUT = RESULTS / 'cloud_coordination_v4_b1_20261215'
ARMS = ('mini_current', 'astra_no_examples', 'astra_examples', 'astra_plan_no_examples', 'astra_plan_examples')


def main():
    load_dotenv(BACKEND / '.env', override=True)
    os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    prior = rows(PRIOR / 'cases.jsonl')
    source = {r['case_id']: r for r in rows(B1 / 'cases.jsonl')}
    assert len(prior) == 96 and all(source[r['case_id']]['arms']['RAG']['safety']['risk_type'] == 'normal_support' for r in prior)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), PRIOR / 'cases.jsonl', B1 / 'cases.jsonl',
             BACKEND / 'agent/support_coordination_v4.py', BACKEND / 'agent/dialogue_prompt_evidence_v3.py']
    manifest = {'scope': '96 previously inspected safety-cleared B1 cases', 'arms': ARMS,
        'models': {'baseline': GENERATOR, 'generation': 'gpt-6.3-astra', 'planner': 'gpt-6-luna'},
        'generation_settings': 'mini temperature 0 max 220, Astra low reasoning max_completion_tokens 1800',
        'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in paths},
        'reuse': 'mini_current from identical prior pilot prompt and audited B1 corpus'}
    manifest = json.loads(json.dumps(manifest)); mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('B1 protocol changed')
    write_json(mp, manifest)
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
    client = OpenAI(timeout=120, max_retries=2)
    base = KnowledgeAgent(db_path=str(DB), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=text).data[0].embedding)

    def run(row):
        meter = CloudMeter(client); CURRENT_METER.set(meter)
        original = source[row['case_id']]; text, emotion = row['post'], original['emotion']
        examples, vector, relevance = Knowledge(base, meter).retrieve_examples_with_embedding(text, emotion, 2)
        if vector is None: raise RuntimeError('Retrieval failed')
        injected = examples[:3000] if relevance >= .55 else ''
        plan = SemanticSupportPlannerV4(meter).plan(text)
        prompts = {False: build_prompt(text, emotion, '', 'none', ''),
                   True: build_prompt(text, emotion, '', 'none', injected)}
        answers, cache = {'mini_current': row['answers']['mini_current']}, {}
        for arm in ARMS[1:]:
            prompt = prompts[arm.endswith('examples') and not arm.endswith('no_examples')]
            if '_plan_' in arm: prompt = coordinated_prompt(prompt, plan)
            if prompt not in cache:
                response = meter.create(model='gpt-6.3-astra', reasoning_effort='low', max_completion_tokens=1800,
                    messages=[{'role': 'user', 'content': prompt}])
                cache[prompt] = response.choices[0].message.content or ''
            answers[arm] = cache[prompt]
        if any('error' in c for c in meter.calls): raise RuntimeError('Provider failed')
        return {'case_id': row['case_id'], 'post': text, 'answers': answers, 'rag_injected': bool(injected),
                'plan_action': plan.action, 'plan_status': plan.status, 'calls': meter.calls}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(run, r): r['case_id'] for r in prior if r['case_id'] not in done}
            for future in concurrent.futures.as_completed(jobs):
                try:
                    append(OUT / 'cases.jsonl', future.result()); done.add(jobs[future])
                    if len(done) % 20 == 0: print(f'B1 coordination {len(done)}/96', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[future], 'error': type(exc).__name__})
    finally: client.close()
    write_json(OUT / 'completion.json', {'complete': len(done) == 96, 'cases': len(done)})
    if len(done) != 96: raise RuntimeError('Incomplete B1 study')


if __name__ == '__main__': main()
