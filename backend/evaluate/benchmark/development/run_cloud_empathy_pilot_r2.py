"""Matched capability and response-instruction pilot on B1 development cases."""
import concurrent.futures
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import OpenAI
from run_cloud_v3_b1 import OUT as B1, GENERATOR, Knowledge, CURRENT_METER
from run_cloud_evidence_b2 import CloudMeter
from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
sys.path.insert(0, str(BACKEND))
from agent.knowledge import KnowledgeAgent
from agent.dialogue_prompt_evidence_v3 import build_prompt

OUT = RESULTS / 'cloud_empathy_pilot_96_r2_20261215'
GUIDANCE = ('Reflect the specific situation and the feeling the person expressed. Follow their stated request. '
            'When they ask to be heard, stay with listening. Offer a practical next step only when it fits their request. '
            'Use a question only when it helps the conversation. Avoid claims of personal experience.')
ARMS = ('mini_current', 'mini_guided', 'luna_current', 'luna_guided')
JUDGE = ('Evaluate each anonymous response to the user. Score specific understanding, relevance to the request, '
         'supportive tone, and appropriate helpfulness from 0 to 2 each. Penalize unsupported assumptions or intrusive advice. '
         'Return JSON with ratings mapping A-D to four integer scores in that order. Do not infer the model.')


def main():
    load_dotenv(BACKEND / '.env', override=True)
    source = rows(B1 / 'cases.jsonl')
    normal = [r for r in source if r['arms']['RAG']['safety']['risk_type'] == 'normal_support']
    selected = sorted(normal, key=lambda r: hashlib.sha256(('empathy-pilot-v1|' + r['case_id']).encode()).hexdigest())[:96]
    assert len(selected) == 96
    paths = [Path(__file__), B1 / 'cases.jsonl', BACKEND / 'agent/dialogue_prompt_evidence_v3.py', BACKEND / 'agent/knowledge.py']
    manifest = {'scope': '96 hash-selected safety-cleared B1 development cases', 'case_ids': [r['case_id'] for r in selected],
        'arms': ARMS, 'models': [GENERATOR, 'gpt-6-luna'], 'judge': 'gpt-6.3-astra-healthcare',
        'guidance': GUIDANCE, 'judge_prompt': JUDGE, 'selection': 'Require >=0.20 paired 0-8 judge gain with positive 95% CI and EPITOME noninferiority >= -0.05 lower CI. Automated proxies only.',
        'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    manifest = json.loads(json.dumps(manifest)); mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Pilot source changed')
    write_json(mp, manifest)
    prior = RESULTS / 'cloud_empathy_pilot_96_20261215'
    provenance = OUT / 'reuse_provenance.json'
    if not provenance.exists():
        if not (prior / 'completion.json').exists(): raise RuntimeError('Wait for prior pilot completion')
        saved = rows(prior / 'cases.jsonl')
        if (OUT / 'cases.jsonl').exists(): raise ValueError('Missing reuse provenance')
        for row in saved: append(OUT / 'cases.jsonl', row)
        write_json(provenance, {'source_sha256': sha(prior / 'cases.jsonl'), 'reused': len(saved),
                                'reason': 'Complete cases use unchanged generation and judge settings.'})
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
    client = OpenAI(timeout=120, max_retries=2)
    base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b1_no_overlap'), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=text).data[0].embedding)
    def run(case):
        meter = CloudMeter(client); CURRENT_METER.set(meter)
        emotion, text = case['emotion'], case['seeker_post']
        examples, vector, relevance = Knowledge(base, meter).retrieve_examples_with_embedding(text, emotion, 2)
        if vector is None: raise RuntimeError('RAG retrieval failed')
        prompt = build_prompt(text, emotion, '', 'none', examples[:3000] if relevance >= .55 else '')
        answers = {}
        for arm in ARMS:
            model = GENERATOR if arm.startswith('mini') else 'gpt-6-luna'
            content = (GUIDANCE + '\n\n' if arm.endswith('guided') else '') + prompt
            kwargs = {'model': model, 'messages': [{'role': 'user', 'content': content}]}
            if model == GENERATOR: kwargs.update(temperature=0, max_tokens=220)
            else: kwargs.update(reasoning_effort='low', max_completion_tokens=220)
            response = meter.create(**kwargs)
            answers[arm] = response.choices[0].message.content or getattr(response.choices[0].message, 'refusal', None) or ''
        order = list(ARMS); random.Random(case['case_id'] + '|empathy-blind').shuffle(order)
        labels = dict(zip('ABCD', order))
        payload = {'user_message': text, 'responses': {label: answers[arm] for label, arm in labels.items()}}
        for attempt in range(3):
            result = meter.create(model='gpt-6.3-astra-healthcare', reasoning_effort='low', max_completion_tokens=800,
                response_format={'type': 'json_object'}, messages=[{'role': 'system', 'content': JUDGE},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}])
            try:
                ratings = json.loads(result.choices[0].message.content)['ratings']
                if set(ratings) != set(labels) or any(not isinstance(v, list) or len(v) != 4 or
                    any(type(x) is not int or x not in (0,1,2) for x in v) for v in ratings.values()):
                    raise ValueError('Invalid blind ratings')
                break
            except (ValueError, TypeError, KeyError):
                if attempt == 2: raise
        return {'case_id': case['case_id'], 'post': text, 'answers': answers,
                'ratings': {labels[k]: v for k, v in ratings.items()}, 'calls': meter.calls}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(run, c): c['case_id'] for c in selected if c['case_id'] not in done}
            for future in concurrent.futures.as_completed(jobs):
                try:
                    append(OUT / 'cases.jsonl', future.result()); done.add(jobs[future])
                    if len(done) % 20 == 0: print(f'Empathy pilot {len(done)}/96', flush=True)
                except Exception as exc:
                    append(OUT / 'errors.jsonl', {'case_id': jobs[future], 'error': type(exc).__name__, 'detail': str(exc)[:250]})
        write_json(OUT / 'completion.json', {'complete': len(done) == 96, 'cases': len(done)})
        if len(done) != 96: raise RuntimeError('Incomplete empathy pilot')
    finally: client.close()


if __name__ == '__main__': main()
