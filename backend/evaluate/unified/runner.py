"""One response collection path with content-addressed resume and offline rescoring."""
import importlib
import json
import time
import uuid
import random
from pathlib import Path
from . import VERSION
from .core import digest, read_jsonl, runtime_input, usage, validate_cases, write_json


def load_plugin(spec):
    module, name = spec.split(':')
    return getattr(importlib.import_module(module),name)


def collect(cases, configurations, adapter, out, identity, split='development'):
    validate_cases(cases,split)
    if not configurations or len({c['id'] for c in configurations}) != len(configurations):
        raise ValueError('Configuration IDs must be unique and nonempty')
    out = Path(out)
    signature = digest({'cases':cases,'configurations':configurations,'identity':identity,'version':VERSION})
    manifest = {'version':VERSION,'signature':signature,'identity':identity,'split':split,
                'expected':len(cases)*len(configurations),'case_ids':[c['case_id'] for c in cases],
                'case_hashes':{c['case_id']:digest(c) for c in cases},
                'input_hashes':{c['case_id']:digest(runtime_input(c)) for c in cases},
                'configurations':configurations}
    manifest['execution_order']='seeded per-case shuffle (154)' if identity.get('execution_order')!='provided' else 'provided'
    path = out/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Resume refused: experiment identity changed')
    write_json(path,manifest)
    if identity.get('record_exposure'):
        root=Path(__file__).resolve().parents[3]
        write_json(root/'backend/evaluate/unified_experiments'/f'{signature}.json',
            {'case_ids':manifest['case_ids'],'split':split,'run':str(out.resolve()),
             'manifest_signature':signature,'usage':'evaluation_or_regression','status':'execution_registered'})
    for case in cases:
        order=list(configurations)
        if identity.get('execution_order')!='provided':
            random.Random('154|'+case['case_id']).shuffle(order)
        for config in order:
            key = digest([case['case_id'],config,signature])
            dest = out/'responses'/f'{key}.json'
            if dest.exists():
                saved = json.loads(dest.read_text())
                if saved['signature'] != signature or saved['response_hash'] != digest(saved['response']) or saved.get('trace_hash')!=digest(saved.get('trace',{})):
                    raise ValueError('Corrupt response cache')
                if saved['status']=='ok':
                    continue
            start = time.perf_counter()
            try:
                result = adapter(runtime_input(case),json.loads(json.dumps(config)))
            except Exception as error:
                write_json(out/'failures'/f'{key}_{uuid.uuid4().hex}.json',
                    {'case_id':case['case_id'],'configuration':config['id'],'signature':signature,
                     'error_type':type(error).__name__,'elapsed_seconds':time.perf_counter()-start,
                     'calls':getattr(error,'calls',[]),'status':'failed; retained in expected denominator'})
                raise
            elapsed = time.perf_counter()-start
            if not isinstance(result['response'],str):
                raise ValueError('Adapter response must be text')
            accounting = usage(result.get('calls',[]),result.get('runtime_elapsed_seconds',elapsed))
            row = {'case_id':case['case_id'],'configuration':config['id'],'signature':signature,
                   'response':result['response'],'response_hash':digest(result['response']),
                   'status':'ok','trace':result.get('trace',{}),'usage':accounting,
                   'calls':result.get('calls',[]),'trace_hash':digest(result.get('trace',{}))}
            row['offline_indexing']=usage(result.get('indexing_calls',[]),result.get('indexing_seconds',0))
            row['indexing_calls']=result.get('indexing_calls',[])
            row['collection_wall_seconds']=elapsed
            row['context_usage']=result.get('context_usage',{})
            write_json(dest,row)
    return manifest


def rescore(cases, run, scorer, scoring_identity):
    run = Path(run)
    manifest = json.loads((run/'manifest.json').read_text())
    reference_only=bool(cases) and all(c.get('reference_only') is True for c in cases)
    if reference_only:
        ids=[c['case_id'] for c in cases]
        if len(set(ids))!=len(ids) or any(not isinstance(i,str) or not i for i in ids):
            raise ValueError('Invalid reference-only case identifiers')
        hashes={c['case_id']:c['input_fingerprint'] for c in cases}
    else:
        validate_cases(cases,manifest['split'])
        hashes={c['case_id']:digest(runtime_input(c)) for c in cases}
    cases = {c['case_id']:c for c in cases}
    if hashes != manifest['input_hashes']:
        raise ValueError('Scoring runtime inputs differ from generation inputs')
    scoring_identity={**scoring_identity,'reference_fingerprint':digest({k:c.get('reference') for k,c in cases.items()})}
    rows = []
    seen=set();config_ids={c['id'] for c in manifest['configurations']}
    for path in sorted((run/'responses').glob('*.json')):
        response = json.loads(path.read_text())
        key=(response['case_id'],response['configuration'])
        if key in seen or key[0] not in cases or key[1] not in config_ids:
            raise ValueError('Duplicate or unexpected response pair')
        seen.add(key)
        if response['signature'] != manifest['signature'] or digest(response['response']) != response['response_hash'] or digest(response.get('trace',{}))!=response.get('trace_hash'):
            raise ValueError('Response provenance mismatch')
        case = cases[response['case_id']]
        cache_key=digest({'case_hash':digest(case),'response_hash':response['response_hash'],
                          'trace_hash':digest(response.get('trace',{})),
                          'configuration':response['configuration'],'scoring_identity':scoring_identity})
        checkpoint=run/'score_cache'/f'{cache_key}.json'
        if checkpoint.exists():
            cached=json.loads(checkpoint.read_text())
            if cached['key']!=cache_key:raise ValueError('Invalid score checkpoint')
            result=cached['result']
        else:
            result=scorer(case,response)
            write_json(checkpoint,{'key':cache_key,'result':result})
        rows.append({'case_id':response['case_id'],'configuration':response['configuration'],
                     'response_hash':response['response_hash'],'scoring_identity':scoring_identity,
                     'result':result})
    write_json(run/'scores'/f'{digest(scoring_identity)}.json',rows)
    return rows
