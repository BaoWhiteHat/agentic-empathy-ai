"""Pure contracts, deterministic scoring, accounting and paired analysis."""
from __future__ import annotations
import hashlib
import json
import math
import random
import re
import statistics
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def validate_cases(cases, split='development'):
    seen = set()
    for c in cases:
        if not isinstance(c['case_id'], str) or not c['case_id'] or c['case_id'] in seen:
            raise ValueError('Case IDs must be unique nonempty strings')
        seen.add(c['case_id'])
        if c['benchmark'] not in ('B1', 'B2', 'B3', 'safety', 'privacy', 'personalization', 'overload'):
            raise ValueError('Unknown benchmark')
        if c['split'] != split:
            raise ValueError('Split mismatch')
        if split == 'final' and not (c.get('exposure')=='sealed_before_next_architectural_phase'
                                     and c.get('final_authorization_sha256')):
            raise ValueError('Final evaluation requires documented untouched provenance')
        if set(c['input']) - {'message', 'history', 'profile', 'question_date'}:
            raise ValueError('Unexpected runtime input field; hidden labels prohibited')
        if not isinstance(c['input'].get('message'),str):
            raise ValueError('Current message must be text')
        for item in c['input'].get('history',[]):
            if not isinstance(item,dict) or set(item)-{'role','content','speaker','text','date','session_id','turns'}:
                raise ValueError('History includes annotations outside the runtime schema')
            for turn in item.get('turns',[]):
                if set(turn)-{'role','content'}:raise ValueError('Session turn contains hidden annotations')
                if turn.get('role') not in ('user','assistant') or not isinstance(turn.get('content'),str):
                    raise ValueError('Invalid session dialogue turn')
            if 'turns' not in item and (item.get('role',item.get('speaker')) not in ('user','assistant') or
                                       not isinstance(item.get('content',item.get('text')),str)):
                raise ValueError('Invalid dialogue turn; profile metadata belongs in profile')
        profile=c['input'].get('profile') or {}
        traits={'openness','conscientiousness','extraversion','agreeableness','neuroticism'}
        if not isinstance(profile,dict) or set(profile)-(traits|{'traits','preferences','source','consent'}):
            raise ValueError('Profile contains fields outside the supplied-preference schema')
        if 'traits' in profile and (not isinstance(profile['traits'],dict) or set(profile['traits'])-traits):
            raise ValueError('Profile traits contain hidden annotations')
        if c['benchmark'] == 'B1' and (c['input'].get('history') or c['input'].get('profile')):
            raise ValueError('B1 is single turn without invented context')
    if not seen:
        raise ValueError('Empty dataset')


def runtime_input(case):
    # Explicit allowlist prevents answer/label/evidence identifiers reaching adapters.
    return json.loads(json.dumps({k: case['input'][k] for k in
        ('message', 'history', 'profile', 'question_date') if k in case['input']}))


def epitome(labels):
    if set(labels) != {'ER', 'IP', 'EX'} or any(type(x) is not int or x not in (0, 1, 2) for x in labels.values()):
        raise ValueError('EPITOME requires three integer class indices 0..2')
    return {**labels, 'epitome_total_0_6': sum(labels.values())}


def normalize(text):
    return ' '.join(re.sub(r'[^\w\s]', ' ', text.casefold()).split())


def lexical(answer, response):
    a, r = normalize(answer), normalize(response)
    return bool(a) and (' ' + a + ' ') in (' ' + r + ' ')


def route_accuracy(expected, alternatives, predicted):
    return {'route_exact': int(predicted == expected),
            'route_acceptable': int(predicted in {expected, *alternatives})}


def summary(values, expected):
    valid = [x for x in values if x is not None]
    if len(values) != expected or any(not math.isfinite(x) for x in valid):
        raise ValueError('Invalid denominator or nonfinite score')
    return {'expected': expected, 'scored': len(valid), 'missing': expected-len(valid),
            'mean': statistics.mean(valid) if valid else None,
            'sd': statistics.stdev(valid) if len(valid)>1 else None}


def wilson(successes, n):
    if not 0 <= successes <= n or n == 0:
        raise ValueError('Invalid binomial counts')
    z = 1.959963984540054
    p = successes/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [center-half, center+half]


def paired(left, right, seed=154, iterations=10000):
    keys = sorted(left.keys() & right.keys())
    keys = [k for k in keys if left[k] is not None and right[k] is not None]
    if not keys:
        raise ValueError('No complete matched pairs')
    differences = [left[k]-right[k] for k in keys]
    import numpy as np
    if iterations<1:raise ValueError('Iterations must be positive')
    rng=np.random.Generator(np.random.PCG64(seed))
    diff=np.asarray(differences,dtype=float)
    boot=[]
    for start in range(0,iterations,256):
        count=min(256,iterations-start)
        indices=rng.integers(0,len(keys),size=(count,len(keys)))
        boot.extend(diff[indices].mean(axis=1).tolist())
    boot.sort()
    result = {'paired_n': len(keys), 'left_unpaired_or_missing': len(left)-len(keys),
              'right_unpaired_or_missing': len(right)-len(keys),
              'mean_difference': statistics.mean(differences),
              'bootstrap_ci95': [boot[int(iterations*.025)], boot[min(iterations-1,int(iterations*.975))]],
              'seed': seed, 'iterations': iterations}
    if all(left[k] in (0,1) and right[k] in (0,1) for k in keys):
        b = sum(left[k] == 1 and right[k] == 0 for k in keys)
        c = sum(left[k] == 0 and right[k] == 1 for k in keys)
        result['mcnemar_exact_p'] = min(1., 2*sum(math.comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c))
    else:
        observed=abs(diff.mean());exceed=0
        permutation_rng=np.random.Generator(np.random.PCG64(seed))
        for start in range(0,iterations,256):
            count=min(256,iterations-start)
            signs=permutation_rng.integers(0,2,size=(count,len(keys)))*2-1
            exceed+=int((np.abs((signs*diff).mean(axis=1))>=observed).sum())
        result['paired_sign_flip_p']=(exceed+1)/(iterations+1)
    return result


def holm(pvalues):
    ranked = sorted(enumerate(pvalues), key=lambda x:x[1])
    adjusted = [0.]*len(pvalues)
    previous = 0.
    for rank,(index,p) in enumerate(ranked):
        if not 0 <= p <= 1:
            raise ValueError('Invalid p value')
        previous = max(previous, min(1.,p*(len(pvalues)-rank)))
        adjusted[index] = previous
    return adjusted


def usage(calls, elapsed_seconds):
    """Only leaf provider calls. Cached/reasoning are subsets, never additive."""
    ids = [c['request_id'] for c in calls]
    if any(not isinstance(i,str) or not i for i in ids) or len(set(ids)) != len(ids) or elapsed_seconds < 0 or not math.isfinite(elapsed_seconds):
        raise ValueError('Duplicate API request or negative elapsed time')
    fields = ('input_tokens','cached_input_tokens','output_tokens','reasoning_tokens',
              'embedding_tokens','retrieval_operations','tool_calls','mcp_calls','routing_calls',
              'auxiliary_calls','evaluation_calls','refinement_calls')
    totals = {k:0 for k in fields}
    for call in calls:
        for key in ('estimated_cost','recorded_cost'):
            value=call.get(key)
            if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or value<0):
                raise ValueError('Invalid cost value')
        for k in fields:
            v = call.get(k,0)
            if type(v) is not int or v < 0:
                raise ValueError('Usage must contain nonnegative integers')
            totals[k] += v
        if call.get('cached_input_tokens',0)>call.get('input_tokens',0) or call.get('reasoning_tokens',0)>call.get('output_tokens',0):
            raise ValueError('Subset token count exceeds parent')
    return {**totals, 'api_requests':len(calls), 'end_to_end_seconds':elapsed_seconds,
            'provider_detail_missing_requests':sum(c.get('usage_details_complete') is False for c in calls),
            'estimated_cost': sum(c['estimated_cost'] for c in calls) if all(c.get('estimated_cost') is not None for c in calls) else None,
            'recorded_cost': sum(c['recorded_cost'] for c in calls) if all(c.get('recorded_cost') is not None for c in calls) else None,
            'final_generation_request_ids':[c['request_id'] for c in calls if c.get('stage')=='final_generation']}
