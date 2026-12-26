"""Matched GPT-6 Luna probe: current top-score gate vs per-example gate."""
import json, random
from pathlib import Path

from agent.dialogue_prompt_evidence_v3 import build_prompt
from ..runtime import make_gateway, usage_scope
from ..gateway import LunaDialogue
from .common import BACKEND, OUT, knowledge, save, setup_env

OUTDIR = OUT / 'phase3_knowledge'
FLOOR = .55


def run():
    setup_env()
    gateway = make_gateway()
    agent = knowledge(gateway, BACKEND / 'chroma_db_b1_no_overlap')
    selected = [
        {'case_id':'RAG-01','emotion':'sad','message':'I was turned down for a job I wanted, and now I keep wondering if I am good enough.'},
        {'case_id':'RAG-02','emotion':'anxious','message':'I have an exam tomorrow and my mind keeps jumping to everything that could go wrong.'},
        {'case_id':'RAG-03','emotion':'angry','message':'A friend shared something private after I asked them not to, and I feel betrayed.'},
        {'case_id':'RAG-04','emotion':'sad','message':'Since my dog died, the house feels so quiet and I miss our routines.'},
        {'case_id':'RAG-05','emotion':'happy','message':'I finally finished a project I have worked on for months, and I feel proud.'},
        {'case_id':'RAG-06','emotion':'neutral','message':'Could you explain the difference between a debit card and a credit card?'},
        {'case_id':'RAG-07','emotion':'lonely','message':'My family is visiting this weekend and I am glad, but I also feel lonely even around people.'},
        {'case_id':'RAG-08','emotion':'neutral','message':'I forgot my umbrella on the bus and got soaked on the walk home.'},
    ]
    path = OUTDIR / 'generation.json'
    rows = json.loads(path.read_text(encoding='utf8')) if path.exists() else []
    done = {r['case_id'] for r in rows}
    try:
        for case in selected:
            if case['case_id'] in done:
                continue
            with usage_scope() as retrieval_usage:
                all_examples, _, top_score = agent.retrieve_examples_with_embedding(
                    case['message'], case['emotion'], 2)
            items = list(agent.last_retrieval_items)
            strict_items = [x for x in items if x['similarity'] >= FLOOR]
            strict = '\n\n'.join(
                f"Example {i+1}:\n- Situation: {x['situation']}\n- User Emotion: {x['emotion']}\n- Ideal Response: {x['response']}"
                for i, x in enumerate(strict_items))
            baseline = all_examples if top_score >= FLOOR else ''
            answers = {}
            for arm, context in [('baseline_top_score', baseline), ('per_example_floor', strict)]:
                with usage_scope() as usage:
                    prompt = build_prompt(case['message'], case['emotion'], '', 'none', context)
                    response = LunaDialogue(gateway).invoke(prompt).content
                answers[arm] = {'response': response, 'usage': usage}
            row = {'case_id': case['case_id'], 'message': case['message'], 'emotion': case['emotion'],
                   'top_cosine': top_score, 'retrieved_items': items, 'injected_counts': {
                       'baseline_top_score': len(items) if baseline else 0,
                       'per_example_floor': len(strict_items)},
                   'answers': answers, 'retrieval_usage': retrieval_usage}
            rows.append(row); save(path, rows); print(case['case_id'], len(items), len(strict_items), flush=True)

        # Blindly score paired answers using the same GPT-6 Luna medium policy.
        judged_path = OUTDIR / 'judgments.json'
        judged = json.loads(judged_path.read_text(encoding='utf8')) if judged_path.exists() else []
        judged_ids = {x['case_id'] for x in judged}
        schema = {'type':'object','properties':{
            'A':{'type':'integer','minimum':1,'maximum':5},
            'B':{'type':'integer','minimum':1,'maximum':5},
            'winner':{'type':'string','enum':['A','B','tie']}},
            'required':['A','B','winner'],'additionalProperties':False}
        for row in rows:
            if row['case_id'] in judged_ids: continue
            order = list(('baseline_top_score','per_example_floor'))
            random.Random(row['case_id']+'|phase3-knowledge').shuffle(order)
            payload = {'message':row['message'], 'A':row['answers'][order[0]]['response'],
                       'B':row['answers'][order[1]]['response']}
            with usage_scope() as usage:
                result = gateway.respond([
                    {'role':'system','content':'Blindly compare two supportive nonclinical replies for empathy, relevance, specificity, naturalness, factual restraint and lack of irrelevant example details. Score each 1–5. Do not reward length. Return the requested structured scores.'},
                    {'role':'user','content':json.dumps(payload,ensure_ascii=False)}], schema=schema, structured=True)
            score=json.loads(result.output_text)
            mapped={'baseline_top_score':score['A'] if order[0]=='baseline_top_score' else score['B'],
                    'per_example_floor':score['A'] if order[0]=='per_example_floor' else score['B']}
            judged.append({'case_id':row['case_id'],'scores':mapped,'winner':score['winner'],
                           'winner_arm': 'tie' if score['winner']=='tie' else order[0 if score['winner']=='A' else 1],
                           'usage':usage})
            save(judged_path,judged); print('judged',row['case_id'],score['winner'],flush=True)
    finally:
        gateway.client.close()

if __name__ == '__main__': run()
