"""python -m backend.evaluate.unified --help"""
import argparse
import json
from pathlib import Path
from .core import file_hash, read_jsonl, write_json
from .runner import collect, load_plugin, rescore
from . import VERSION

ROOT = Path(__file__).resolve().parent


def freeze(verify=False):
    files = sorted(p for p in ROOT.rglob('*') if p.is_file() and
                   '__pycache__' not in p.parts and p.name != 'freeze.json')
    hashes = {p.relative_to(ROOT).as_posix():file_hash(p) for p in files}
    path = ROOT/'freeze.json'
    if verify:
        frozen=json.loads(path.read_text())
        if frozen['files'] != hashes:
            raise ValueError('Evaluation freeze mismatch; issue a new version before changing scoring')
        from .release import verify_assets
        verify_assets()
        if frozen.get('status')=='authoritative':
            acceptance=ROOT.parents[2]/'backend/evaluate/unified_validation/acceptance.json'
            if file_hash(acceptance)!=frozen['acceptance_sha256']:raise ValueError('Release acceptance evidence changed')
    else:
        if path.exists():
            raise ValueError('Freeze already exists; do not silently overwrite')
        write_json(path,{'version':VERSION,'status':'implementation candidate; research certification pending',
                         'files':hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p=sub.add_parser('import-responses')
    for option in ('cases','configurations','responses','identity','input-hashes','run'):
        p.add_argument('--'+option,required=True)
    p=sub.add_parser('run-final-b3')
    p.add_argument('--authorization',required=True)
    p.add_argument('--run',required=True)
    for name in ('prepare','run','evaluate'):
        p=sub.add_parser(name)
        p.add_argument('--benchmark',required=True,choices=('B1','B2','B3','safety','overload'))
        p.add_argument('--run',required=True)
        p.add_argument('--dataset',choices=('synthetic240','cradle_dev','cradle_test'))
        p.add_argument('--authorization')
        if name=='run':
            p.add_argument('--configuration',action='append')
            p.add_argument('--limit',type=int)
        if name=='evaluate':
            p.add_argument('--metric',choices=('primary','quality','supplementary'),default='primary')
    for name in ('collect','score'):
        p = sub.add_parser(name)
        p.add_argument('--cases',required=True,help='Canonical development JSONL, never a sealed source dataset')
        p.add_argument('--run',required=True)
        p.add_argument('--plugin',required=True,help='module:function adapter or scorer')
        p.add_argument('--identity',required=True,help='JSON file with exact model, source and protocol hashes')
        if name=='collect':
            p.add_argument('--configurations',required=True)
    sub.add_parser('freeze')
    sub.add_parser('verify-freeze')
    args = parser.parse_args()
    if getattr(args,'dataset',None) and getattr(args,'benchmark',None)!='safety':
        parser.error('--dataset is an option for the Safety supporting analysis')
    if args.command=='import-responses':
        freeze(True)
        from .migration import import_responses
        result=import_responses(read_jsonl(args.cases),json.loads(Path(args.configurations).read_text()),
            args.responses,args.run,json.loads(Path(args.identity).read_text()),json.loads(Path(args.input_hashes).read_text()))
        print(json.dumps(result,indent=2));return
    if args.command=='run-final-b3':
        freeze(True)
        from .holdout import load_b3
        from .adapters import CONFIGURATIONS,production_adapter
        cases=load_b3(authorization_manifest=args.authorization)
        configs=[c for c in CONFIGURATIONS if c['id'] in ('rag_only','rag_memory','rag_ocean','agentic','full_pipeline')]
        repo=ROOT.parents[2]
        adapter=production_adapter(repo/'backend/chroma_db_b2_revised')
        identity={'evaluation_freeze_sha256':file_hash(ROOT/'freeze.json'),
                  'record_exposure':True,
                  'authorization_sha256':file_hash(args.authorization),'model':'gpt-6-luna','effort':'low',
                  'runtime_sources':{p.relative_to(repo).as_posix():file_hash(p) for folder in
                      ('backend/agent','backend/core','backend/soulmate_runtime') for p in (repo/folder).rglob('*')
                      if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.md','.yaml','.yml','.toml','.txt')},
                  'adapter_sha256':file_hash(ROOT/'adapters.py')}
        from dataclasses import asdict
        identity['model_policy']=asdict(adapter.gateway.policy)
        from .provenance import corpus_fingerprint
        identity['corpus_fingerprint']=corpus_fingerprint(adapter.system.knowledge)
        print(json.dumps(collect(cases,configs,adapter,args.run,identity,split='final'),indent=2));return
    if args.command=='prepare':
        if args.dataset in ('cradle_dev','cradle_test'):
            if args.benchmark!='safety':raise ValueError('CRADLE is a Safety supporting dataset')
            from .cradle import load as load_cradle,scoring_metadata
            cases,source=load_cradle(args.dataset,args.authorization)
            write_json(Path(args.run)/'scoring_references.json',scoring_metadata(cases,source))
            print('Prepared CRADLE metadata only; raw source text was not persisted:',len(cases))
            return
        from .suites import prepare
        print('Prepared cases:',len(prepare(args.benchmark,args.run)))
        return
    if args.command in ('run','evaluate'):
        from .commands import run,score
        freeze(True)
        if args.command=='run':
            if args.limit is not None and args.limit<1:raise ValueError('Limit must be positive')
            result=run(args.benchmark,args.run,args.configuration,args.limit,args.dataset,args.authorization)
        else:result=score(args.benchmark,args.run,args.metric,args.authorization,args.dataset)
        print(json.dumps(result,indent=2))
        return
    if args.command in ('freeze','verify-freeze'):
        freeze(args.command=='verify-freeze')
        print('Freeze verified' if args.command=='verify-freeze' else 'Candidate frozen')
        return
    freeze(True)
    cases = read_jsonl(args.cases)
    identity = json.loads(Path(args.identity).read_text())
    if args.command=='collect':
        identity={**identity,'record_exposure':True}
        result = collect(cases,json.loads(Path(args.configurations).read_text()),
                         load_plugin(args.plugin),args.run,identity)
    else:
        result = rescore(cases,args.run,load_plugin(args.plugin),identity)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
