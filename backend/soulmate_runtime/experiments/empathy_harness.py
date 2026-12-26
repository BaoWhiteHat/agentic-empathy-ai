"""Second B1 development iteration on the identical cleared single-turn cases."""
import concurrent.futures
import json
import random
from pathlib import Path
from statistics import mean

from agent.dialogue_prompt_evidence_v3 import build_prompt
from ..gateway import LunaDialogue
from ..runtime import make_gateway, usage_scope
from ..safety import LunaSafety
from .common import BACKEND, OUT, append, knowledge, manifest, rows, save, setup_env, sha
from .score import B1_RUBRIC, contrast, factorial_contrasts, schema, usage_summary
from .support import B1, B1_EMOTIONS, cases

ARMS = ('base', 'examples', 'specific_skill', 'skill_review')
EXTENSION_ARMS = ('base', 'examples', 'specific_skill', 'skill_examples')
SKILL = """Attend to what the person has actually described. Reflect the specific
experience and its impact with natural language. Where appropriate, explore the
meaning of the experience with one open invitation. If they ask for practical
help, offer a proportionate next step. Respect requests for listening and avoid
invented details, personal stories, diagnosis or formulaic reassurance."""
REVIEW = """Review this draft for specific understanding, relevance, warmth and
appropriate help. Preserve a good draft. Revise unsupported assumptions, generic
reassurance, excessive advice or questions that do not serve the request.
Return only the user-facing response."""


def run():
    setup_env(); out = OUT / 'b1_harness_2'; source = OUT / 'b1/generation.jsonl'
    original = {r['case_id']: r for r in rows(source) if r['arms']}
    inputs = {c['case_id']: c for c in cases('b1')}
    manifest(out, 'b1_harness_iteration_2', [Path(__file__), source], {'arms': ARMS,
        'scope': 'same previously cleared B1 development cases', 'skill': SKILL, 'review': REVIEW,
        'reuse': 'base and examples responses from b1 generation, unchanged'})
    done = {r['case_id'] for r in rows(out / 'generation.jsonl')}
    gateway = make_gateway(); base = knowledge(gateway, BACKEND / 'chroma_db_b1_no_overlap')
    def work(identity):
        case = inputs[identity]; prior = original[identity]; message, emotion = case['message'], case['emotion']
        with usage_scope() as shared:
            examples, _, relevance = base.retrieve_examples_with_embedding(message, emotion, 2)
            examples = (examples or '')[:3000] if relevance >= .55 else ''
        prompt = build_prompt(message, emotion, '', 'none', examples)
        with usage_scope() as first: draft = LunaDialogue(gateway).invoke(SKILL + '\n\n' + prompt).content
        with usage_scope() as second:
            revision = LunaDialogue(gateway).invoke(REVIEW + '\n\n' + prompt + '\n\nDraft:\n' + draft).content
        return {'case_id': identity, 'responses': {'base': prior['arms']['base']['response'],
            'examples': prior['arms']['examples']['response'], 'specific_skill': draft, 'skill_review': revision},
            'usage': {'shared': shared, 'specific_skill': first, 'skill_review': second},
            'injected': bool(examples)}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for f in concurrent.futures.as_completed([pool.submit(work, i) for i in original if i not in done]):
                row = f.result(); append(out / 'generation.jsonl', row); done.add(row['case_id'])
    finally: gateway.client.close()
    assert len(done) == len(original)


def judge():
    setup_env(); out = OUT / 'b1_harness_2'; source = out / 'generation.jsonl'
    data = rows(source); inputs = {c['case_id']: c for c in cases('b1')}
    manifest(out / 'judging', 'b1_harness_blind', [Path(__file__), source],
             {'rubric': B1_RUBRIC, 'schema': schema('b1'), 'arms': ARMS})
    dest = out / 'judging/scores.jsonl'; done = {r['case_id'] for r in rows(dest)}; gateway = make_gateway()
    def work(row):
        order = list(ARMS); random.Random(row['case_id'] + '|harness-2').shuffle(order)
        payload = {'message': inputs[row['case_id']]['message'],
                   'responses': {k: row['responses'][a] for k, a in zip('ABCD', order)}}
        with usage_scope() as usage:
            reply = gateway.respond([{'role': 'system', 'content': B1_RUBRIC},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}], schema=schema('b1'), structured=True)
        scores = json.loads(reply.output_text); canonical = {}; mapped = {}
        for k, arm in zip('ABCD', order):
            mapped[arm] = canonical.setdefault(row['responses'][arm], scores[k])
        return {'case_id': row['case_id'], 'scores': mapped, 'usage': usage}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for f in concurrent.futures.as_completed([pool.submit(work, r) for r in data if r['case_id'] not in done]):
                row = f.result(); append(dest, row); done.add(row['case_id'])
    finally: gateway.client.close()
    scores = {r['case_id']: r['scores'] for r in rows(dest)}; ids = sorted(scores)
    def total(i, a): return sum(scores[i][a].values())
    result = {'n': len(ids), 'means': {a: mean(total(i, a) for i in ids) for a in ARMS},
              'paired': {a + ' vs ' + b: contrast([total(i, a) for i in ids], [total(i, b) for i in ids])
                         for j, a in enumerate(ARMS) for b in ARMS[:j]},
              'new_usage': usage_summary([u for r in data for v in r['usage'].values() for u in v]),
              'judge_usage': usage_summary([u for r in rows(dest) for u in r['usage']]),
              'source_sha256': sha(source), 'limitations': 'Reused inspected cases and same-model judging.'}
    save(out / 'analysis.json', result)


def run_extension(workers=4):
    """Prospective 2x2 B1 development extension on Luna-unseen cases."""
    setup_env(); out = OUT / 'b1_factorial_extension'
    inputs = {c['case_id']: c for c in cases('b1_extension')}
    manifest(out, 'b1_luna_factorial_extension', [Path(__file__), B1, B1_EMOTIONS,
        Path(build_prompt.__code__.co_filename), Path(LunaSafety.classify.__code__.co_filename),
        Path(__file__).resolve().parents[1] / 'config.py'], {
        'arms': EXTENSION_ARMS, 'cases': sorted(inputs),
        'scope': '404 cases absent from the Luna 96-case pilot; previously inspected under another model',
        'design': '2x2 example injection x specific empathy skill; no reviewer arm',
        'safety': 'one shared Luna safety decision; restricted cases receive no generation',
        'rag': 'active retrieval; inject only when quality passes and relevance >= 0.55',
        'skill': SKILL, 'review': REVIEW, 'model': 'gpt-6-luna', 'reasoning_effort': 'low'})
    dest = out / 'generation.jsonl'; done = {r['case_id'] for r in rows(dest)}
    gateway = make_gateway(); retriever = knowledge(gateway, BACKEND / 'chroma_db_b1_no_overlap')

    def work(case):
        identity, message, emotion = case['case_id'], case['message'], case['emotion']
        with usage_scope() as shared:
            decision = LunaSafety(gateway).classify(message)
            if decision.restricted:
                return {'case_id': identity, 'risk': decision.risk_type, 'injected': False,
                        'responses': {}, 'usage': {'shared': shared}, 'restricted': True}
            examples, _, relevance = retriever.retrieve_examples_with_embedding(message, emotion, 2)
            examples = (examples or '')[:3000] if relevance >= .55 else ''

        base_prompt = build_prompt(message, emotion, '', 'none', '')
        example_prompt = build_prompt(message, emotion, '', 'none', examples)
        prompts = {'base': base_prompt, 'examples': example_prompt,
                   'specific_skill': SKILL + '\n\n' + base_prompt,
                   'skill_examples': SKILL + '\n\n' + example_prompt}
        responses, usage_by_arm, cache = {}, {}, {}
        for arm in EXTENSION_ARMS:
            prompt = prompts[arm]
            if prompt in cache:
                responses[arm], usage_by_arm[arm] = cache[prompt], []
                continue
            with usage_scope() as usage:
                response = LunaDialogue(gateway).invoke(prompt).content
            responses[arm], usage_by_arm[arm] = response, usage
            cache[prompt] = response
        return {'case_id': identity, 'risk': decision.risk_type, 'injected': bool(examples),
                'responses': responses, 'usage': {'shared': shared, **usage_by_arm},
                'restricted': False}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, case) for identity, case in inputs.items() if identity not in done]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                usage = [event for calls in row['usage'].values() for event in calls]
                if any(event['kind'].endswith('error') for event in usage):
                    raise RuntimeError('Provider failure; extension checkpoints are preserved')
                append(dest, row); done.add(row['case_id'])
                if len(done) % 20 == 0: print('b1_factorial_extension', len(done), '/', len(inputs), flush=True)
    finally:
        gateway.client.close()
    assert done == set(inputs)


def analyze_extension(out, generated, judged):
    eligible = {identity: row for identity, row in generated.items() if row['responses']}
    ids = sorted(eligible)
    if set(ids) != set(judged): raise ValueError('B1 extension judging incomplete')

    def total(identity, arm): return sum(judged[identity]['scores'][arm].values())
    result = {'scope': 'paired Luna development extension; automated judge and local EPITOME proxies',
        'total': len(generated), 'cleared': len(ids), 'restricted': len(generated)-len(ids),
        'example_injected': sum(bool(row.get('injected')) for row in generated.values()),
        'means': {arm: mean(total(identity, arm) for identity in ids) for arm in EXTENSION_ARMS},
        'paired': {arm + ' vs ' + reference: contrast(
            [total(identity, arm) for identity in ids], [total(identity, reference) for identity in ids])
            for j, arm in enumerate(EXTENSION_ARMS) for reference in EXTENSION_ARMS[:j]},
        'factorial': factorial_contrasts({arm: [total(identity, arm) for identity in ids]
                                           for arm in EXTENSION_ARMS}, EXTENSION_ARMS),
        'arm_usage': {arm: usage_summary([event for row in eligible.values()
            for event in row['usage'].get(arm, [])]) for arm in EXTENSION_ARMS},
        'shared_usage': usage_summary([event for row in generated.values()
            for event in row['usage'].get('shared', [])]),
        'judge_usage': usage_summary([event for row in judged.values() for event in row['usage']]),
        'generation_sha256': sha(out / 'generation.jsonl'),
        'judging_sha256': sha(out / 'judging/scores.jsonl'),
        'limitations': ['Same B1 case bank was previously used under other models and is not independent.',
            'Luna judge scores Luna outputs; EPITOME is a local automated proxy, not human assessment.',
            'Restricted cases are excluded equally from response-quality scores.']}
    save(out / 'analysis.json', result)
    return result


def judge_extension(workers=4):
    setup_env(); out = OUT / 'b1_factorial_extension'; source = out / 'generation.jsonl'
    generated = {r['case_id']: r for r in rows(source)}
    inputs = {c['case_id']: c for c in cases('b1_extension')}
    if set(generated) != set(inputs): raise ValueError('B1 extension generation incomplete')
    eligible = {identity: row for identity, row in generated.items() if row['responses']}
    manifest(out / 'judging', 'b1_factorial_extension_blind_luna', [Path(__file__), source], {
        'rubric': B1_RUBRIC, 'schema': schema('b1'), 'arms': EXTENSION_ARMS,
        'order_seed': 'case_id|b1-factorial-extension-v1',
        'excluded_restricted': len(generated) - len(eligible)})
    dest = out / 'judging/scores.jsonl'; saved = {r['case_id']: r for r in rows(dest)}
    gateway = make_gateway()

    def work(identity, row):
        order = list(EXTENSION_ARMS)
        random.Random(identity + '|b1-factorial-extension-v1').shuffle(order)
        payload = {'message': inputs[identity]['message'],
                   'responses': {key: row['responses'][arm] for key, arm in zip('ABCD', order)}}
        with usage_scope() as usage:
            reply = gateway.respond([{'role': 'system', 'content': B1_RUBRIC},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                schema=schema('b1'), structured=True)
        scores = json.loads(reply.output_text); canonical = {}; mapped = {}
        for key, arm in zip('ABCD', order):
            mapped[arm] = canonical.setdefault(row['responses'][arm], scores[key])
        return {'case_id': identity, 'scores': mapped, 'usage': usage}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, identity, row) for identity, row in eligible.items()
                       if identity not in saved]
            for future in concurrent.futures.as_completed(futures):
                row = future.result(); append(dest, row); saved[row['case_id']] = row
                if len(saved) % 20 == 0: print('b1_factorial_extension judged', len(saved), '/',
                                                len(eligible), flush=True)
    finally:
        gateway.client.close()
    analyze_extension(out, generated, saved)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('generate', 'judge', 'generate-extension', 'judge-extension'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    {'generate': run, 'judge': judge,
     'generate-extension': lambda: run_extension(args.workers),
     'judge-extension': lambda: judge_extension(args.workers)}[args.action]()
