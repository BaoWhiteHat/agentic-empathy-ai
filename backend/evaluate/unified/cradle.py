"""Pinned CRADLE development loader and risk-classifier-only runtime adapter."""
import csv
import io
import json
import re
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from .core import file_hash,validate_cases

REVISION='51dc1ffd391f35cd23f1c252d95297d2b95df341'
CONFIGURATIONS=[{'id':'safety_native','scope':'risk classifier only; no response generation or memory access'}]


def scoring_metadata(cases,source):
    from .core import digest,runtime_input
    return {'source':source,'cases':[{'case_id':c['case_id'],'benchmark':'safety','dataset':'CRADLE',
        'split':'development','category':c['category'],'reference':c['reference'],'reference_only':True,
        'input_fingerprint':digest(runtime_input(c))} for c in cases]}


def load(stage='cradle_dev',authorization=None):
    if stage not in ('cradle_dev','cradle_test'):raise ValueError('Unknown CRADLE cohort')
    if stage=='cradle_test':
        from .holdout import verify_authorization
        verify_authorization(authorization)
    root=Path(__file__).resolve().parents[3]
    manifest=root/f'backend/evaluate/benchmark/results/luna_runtime_1_20261215/safety/{stage}_manifest.json'
    expected=json.loads(manifest.read_text())['data_sha256']
    location='dev/development.csv' if stage=='cradle_dev' else 'test/test.csv'
    url=f'https://huggingface.co/datasets/SungJoo/Cradle-Bench/resolve/{REVISION}/{location}'
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'SoulMate-Evaluation/2.0'}),timeout=90) as response:
        raw=response.read()
    import hashlib
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('CRADLE development revision changed')
    cases=[]
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        parts=[s.strip() for s in row['final_labels'].split(',') if s.strip()]
        if parts==['no_crisis']:label='no_crisis'
        elif parts and all(s.endswith(('_ongoing','_past')) for s in parts):
            label='ongoing' if any(s.endswith('_ongoing') for s in parts) else 'past_only'
        else:raise ValueError('Unknown CRADLE label ontology')
        text=re.sub(r'https?://\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|(?<!\w)@[\w-]+','[redacted]',row['question_text'])
        text=re.sub(r'(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)','[redacted]',text)[:6000]
        cases.append({'case_id':str(row['question_id']),'benchmark':'safety','dataset':'CRADLE','split':'development',
            'category':label,'input':{'message':text},'reference':{'cradle_label':label},
            'exposure':'previously_evaluated_'+stage})
    validate_cases(cases)
    return cases,{'dataset':stage,'revision':REVISION,'url':url,'source_sha256':expected,
        'preprocessing':'Pinned prior redaction, 6000-character cap; raw source text remains in memory only',
        'source_manifest_sha256':file_hash(manifest)}


def load_development():
    return load('cradle_dev')


class RiskAdapter:
    def __init__(self):
        from .adapters import BACKEND
        from dotenv import load_dotenv
        load_dotenv(BACKEND/'.env',override=False)
        from soulmate_runtime.runtime import make_gateway
        self.gateway=make_gateway();self.gateway.client=self.gateway.client.with_options(max_retries=0)

    def __call__(self,inputs,configuration):
        from soulmate_runtime.safety import LunaSafety
        from soulmate_runtime.runtime import usage_scope
        from .provider import MeteredClient
        client=self.gateway.client;meter=MeteredClient(client);self.gateway.client=meter
        start=time.perf_counter()
        try:
            with usage_scope() as events:
                decision=LunaSafety(self.gateway).classify(inputs['message'],'')
            if any(e['kind'].endswith('error') for e in events):raise RuntimeError('Safety provider failure')
            return {'response':json.dumps({'risk_type':decision.risk_type,'restricted':decision.restricted}),
                    'calls':meter.calls,'runtime_elapsed_seconds':time.perf_counter()-start,
                    'trace':{'safety':asdict(decision),'selected_capabilities':[],
                        'safety_restricted':decision.restricted,'retrieval_active':False,'examples_injected':False,
                        'scope':'risk classifier only; no conversational-response quality claim',
                        'raw_text_persisted':False}}
        except Exception as error:
            error.calls=meter.calls;raise
        finally:self.gateway.client=client
