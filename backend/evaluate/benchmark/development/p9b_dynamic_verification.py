"""One-arm rerun using the saved P9B final collector and scorer; no runtime changes."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'backend')]
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development import phase8_screen as p8
from backend.evaluate.benchmark.development import phase9b_final_campaign as final
from backend.evaluate.unified import commands
from backend.evaluate.unified.core import file_hash, write_json

OUT = ROOT / 'backend/evaluate/benchmark/results/phase9b/dynamic_verification'
DOC = ROOT / 'docs/revision/p9b_dynamic_verification'
PROTOCOL = DOC / 'verification_protocol.md'
ARM = 'p9b_optimized_dynamic'
REPETITION = 'p9b_dynamic_verification_01'

def preflight():
    freeze = json.loads((ROOT/'docs/revision/phase_7/architecture_freeze.json').read_text(encoding='utf-8'))
    mismatch = []
    for name, expected in freeze['sources'].items():
        path = ROOT/name
        if not path.is_file() or file_hash(path) != expected: mismatch.append(name)
    bound_paths = {
        'protocol_sha256': final.PROTOCOL, 'runner_sha256': Path(final.__file__),
        'gate_sha256': Path(final.gate.__file__),
        'adapter_sha256': ROOT/'backend/evaluate/unified/adapters.py',
        'provider_sha256': ROOT/'backend/evaluate/unified/provider.py',
        'frozen_engine_sha256': ROOT/'backend/evaluate/unified/freeze.json',
    }
    config = next(c for c in final.configurations() if c['id'] == ARM)
    manifest_sources = {}
    for bench, n in [('B1',80),('B2',72),('B3',80)]:
        for rep in final.REPS:
            path=final.OUT/bench/rep/'run/manifest.json'
            m=json.loads(path.read_text(encoding='utf-8')); ident=m['identity']
            for key,source in bound_paths.items():
                if ident.get(key)!=file_hash(source): mismatch.append(f'{bench}/{rep}/{key}')
            for key,name in [('case_jsonl_sha256','cases.jsonl'),('selection_manifest_sha256','selection_manifest.json')]:
                if ident.get(key)!=file_hash(p7.P5C/bench/name): mismatch.append(f'{bench}/{rep}/{key}')
            saved=next(c for c in m['configurations'] if c['id']==ARM)
            if saved!=config: mismatch.append(f'{bench}/{rep}/configuration')
            if ident.get('case_count')!=n or ident.get('protected_partitions_opened') is not False: mismatch.append(f'{bench}/{rep}/cohort')
            manifest_sources[f'{bench}/{rep}']={'sha256':file_hash(path),'identity':ident}
    p7.verify_engine_freeze(True)
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    policy=asdict(GRAPH_POLICY)
    for name,entry in manifest_sources.items():
        if entry['identity']['model_policy']!=policy: mismatch.append(f'{name}/model_policy')
    result={'status':'passed' if not mismatch else 'mismatch_abort','mismatches':mismatch,
        'configuration':config,'model_policy':policy,'historical_architecture_source_count':len(freeze['sources']),
        'architecture_freeze_sha256':file_hash(ROOT/'docs/revision/phase_7/architecture_freeze.json'),
        'bound_source_hashes':{k:{'path':str(v.relative_to(ROOT)),'sha256':file_hash(v)} for k,v in bound_paths.items()},
        'verification_protocol_sha256':file_hash(PROTOCOL),'verification_runner_sha256':file_hash(Path(__file__)),
        'historical_manifests':manifest_sources,'protected_partitions_opened':False,
        'price_snapshot':p7.PRICE_SNAPSHOT,'cohort_sizes':{'B1':80,'B2':72,'B3':80}}
    DOC.mkdir(parents=True,exist_ok=True)
    write_json(DOC/'verification_manifest.json',result)
    if mismatch: raise RuntimeError('Version identity mismatch; no provider calls: '+', '.join(mismatch))
    return result

def run_one(bench):
    prior=preflight()
    cases,selection=p7._load_cases(bench)
    if len(cases)!=prior['cohort_sizes'][bench]: raise ValueError('Unexpected development case count')
    root=OUT/bench/REPETITION
    safety=p8._run_safety(cases,file_hash(p7.P5C/bench/'selection_manifest.json'),run_id=f'{bench}_{REPETITION}',run_root=root)
    base=p7._make_adapter(bench,cases,safety)
    bound=p7._TrackedBoundAdapter(final.FinalAdapter(base),cases,safety)
    ident=final._identity(bench,REPETITION,cases,selection,safety)
    ident.update(phase='P9B Dynamic single-arm verification',configurations=[ARM],
        verification_protocol_sha256=file_hash(PROTOCOL),verification_runner_sha256=file_hash(Path(__file__)),
        shared_safety_binding='fresh canonical Safety decision per case, single Dynamic arm')
    bound.install_shared_safety()
    try: manifest=p7._collect_resumable(cases,[prior['configuration']],bound,root/'run',ident,'development')
    finally:
        bound.restore_safety()
        memory=getattr(base.system,'memory',None)
        if memory is not None and hasattr(memory,'close'):memory.close()
    if bench=='B2':
        from backend.evaluate.benchmark.development import phase7_b2_score_compat as compat
        compat.install()
    for metric in (('primary','supplementary') if bench in ('B2','B3') else ('primary',)):
        report=commands.score(bench,root/'run',metric=metric)
        write_json(root/'run/reports'/f'{metric}.json',report)
    write_json(root/'generation_completion.json',{'benchmark':bench,'signature':manifest['signature'],
        'expected':manifest['expected'],'responses':len(list((root/'run/responses').glob('*.json'))),
        'failures':len(list((root/'run/failures').glob('*.json')))})
    print(f'{bench}: generation and scoring complete',flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['preflight']:preflight();print('Preflight passed')
    elif sys.argv[1:]==['all']:
        for bench in ('B1','B2','B3'):run_one(bench)
    else:raise SystemExit('Use preflight or all')
