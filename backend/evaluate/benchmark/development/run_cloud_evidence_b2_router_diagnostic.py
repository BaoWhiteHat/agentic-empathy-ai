"""Compare Agentic and Full on the same B2 evidence, reusing identical responses.

Only a changed prompt is generated. The saved listwise selection is held fixed so
the comparison isolates source routing. This diagnostic uses the lexical B2 scorer.
"""
import concurrent.futures
import json
import sys
import time
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import OpenAI

from local_v3_common import ROOT, BACKEND, RESULTS, append, rows, sha, write_json
from run_cloud_evidence_b2_r3 import CloudMeter
from run_cloud_v3_b1 import GENERATOR, Knowledge, CURRENT_METER
from run_v3_memory_controls_b2_additional150 import load_partition
from run_benchmark_b2_200_revised import prepare_history, score_answer
sys.path.insert(0, str(BACKEND))
from agent.context_evidence_v3 import format_memory, token_count
from agent.dialogue_prompt_evidence_v3 import build_prompt
from agent.utility_router_v3 import UtilityRouterV3
from agent.knowledge import KnowledgeAgent

SOURCE = RESULTS / 'cloud_evidence_b2_150_r3_20261215'
OUT = RESULTS / 'cloud_evidence_b2_router_150_20261215'


def main():
    load_dotenv(BACKEND / '.env', override=True)
    assert json.loads((SOURCE / 'completion.json').read_text())['complete']
    _, ids, cases = load_partition()
    saved = {r['case_id']: r for r in rows(SOURCE / 'cases.jsonl')}
    emotions = {r['case_id']: r['query_emotion'] for r in rows(RESULTS / 'cloud_v3_b2_additional150_resume_20261215/case_results.jsonl')}
    assert set(saved) == set(ids) == set(emotions)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'scope': 'matched source-routing diagnostic', 'source_sha256': sha(SOURCE / 'cases.jsonl'),
        'policy': 'UtilityRouterV3 versus fixed full using identical saved listwise evidence',
        'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in [__import__('pathlib').Path(__file__),
            BACKEND / 'agent/utility_router_v3.py', BACKEND / 'agent/dialogue_prompt_evidence_v3.py']}}
    mp = OUT / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest: raise ValueError('Diagnostic source changed')
    write_json(mp, manifest)
    done = {r['case_id'] for r in rows(OUT / 'cases.jsonl')}
    client = OpenAI(timeout=120, max_retries=2)
    base = KnowledgeAgent(db_path=str(BACKEND / 'chroma_db_b2_revised'), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: CURRENT_METER.get().embed(
        model='text-embedding-3-small', input=text).data[0].embedding)

    def evaluate(i):
        meter = CloudMeter(client); CURRENT_METER.set(meter)
        case, row = cases[i], saved[i]; full = row['arms']['listwise']; route = full['route']
        turns = {t['record_id']: {'input': t['user_input'], 'response': t['assistant_response'], 'time': t['timestamp']}
                 for t in prepare_history(case)['turns']}
        memory = format_memory([turns[k] for k in full['selected_ids']])
        op = route.get('operational_metrics', {})
        assert token_count(memory) == op.get('selected_memory_tokens', 0)
        decision = UtilityRouterV3().decide(str(case['question']), memory, {}, emotion=emotions[i],
            rag_available=bool(route.get('use_rag')), rag_relevance=1 if route.get('use_rag') else 0)
        if row['risk_type'] != 'normal_support' or decision.memory == bool(route.get('use_memory')):
            response = full['response']; reused = True
        else:
            examples = ''
            if decision.rag:
                examples, _, _ = Knowledge(base, meter).retrieve_examples_with_embedding(str(case['question']), emotions[i], 2)
                examples = (examples or '')[:3000]
            prompt = build_prompt(str(case['question']), emotions[i], memory if decision.memory else '', 'none', examples,
                                  str(case['question_date']))
            answer = meter.create(model=GENERATOR, temperature=0, max_tokens=220, messages=[{'role': 'user', 'content': prompt}])
            response = answer.choices[0].message.content or ''; reused = False
        if any('error' in c for c in meter.calls): raise RuntimeError('Provider failed')
        return {'case_id': i, 'risk_type': row['risk_type'], 'full_correct': full['correct'],
                'agentic_correct': bool(score_answer(response, case['answer'])[3] == 1),
                'agentic_memory': decision.memory, 'full_memory': bool(route.get('use_memory')),
                'response': response, 'response_reused': reused, 'calls': meter.calls}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(evaluate, i): i for i in ids if i not in done}
            for future in concurrent.futures.as_completed(jobs):
                try: append(OUT / 'cases.jsonl', future.result()); done.add(jobs[future])
                except Exception as exc: append(OUT / 'errors.jsonl', {'case_id': jobs[future], 'error': type(exc).__name__, 'detail': str(exc)[:160]})
        write_json(OUT / 'completion.json', {'complete': len(done) == 150, 'cases': len(done)})
        if len(done) != 150: raise RuntimeError('Incomplete routing diagnostic')
    finally: client.close()


if __name__ == '__main__': main()
